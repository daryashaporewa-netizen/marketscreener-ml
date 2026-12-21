
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.service.config import Settings
from src.service.schemas import (
    FEATURE_COLUMNS,
    IDX_CLOSE,
    IDX_HIGH,
    IDX_LOW,
    IDX_OPEN,
    IDX_VOLUME,
    LOOKBACK_STEPS,
    MINUTE_MS,
    Reason,
    WindowItem,
    WindowStatus,
)


class WindowRejected(Exception):

    def __init__(
        self,
        status: WindowStatus,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{status.value}: {reason}")
        self.status = status
        self.reason = reason
        self.details = details or {}


@dataclass(frozen=True)
class ValidatedWindow:

    symbol: str
    array: np.ndarray
    window_start_ms: int
    window_end_ms: int
    num_points: int
    timestamps: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ValidationContext:

    allowed_symbols: frozenset[str]
    max_window_age_ms: int | None
    clock_skew_ms: int
    rd_lag_ms: int
    require_closed_confirmation: bool
    require_explicit_timestamps: bool
    now_ms: int

    timeframe: str
    lookback_steps: int
    feature_columns: tuple[str, ...]

    @staticmethod
    def from_settings(settings: Settings, *, now_ms: int) -> "ValidationContext":
        return ValidationContext(
            allowed_symbols=load_allowed_symbols(settings),
            max_window_age_ms=settings.max_window_age_ms,
            clock_skew_ms=settings.clock_skew_ms,
            rd_lag_ms=settings.rd_lag_ms,
            require_closed_confirmation=settings.require_closed_confirmation,
            require_explicit_timestamps=settings.require_explicit_timestamps,
            now_ms=now_ms,
            timeframe="1m",
            lookback_steps=LOOKBACK_STEPS,
            feature_columns=FEATURE_COLUMNS,
        )


def load_allowed_symbols(settings: Settings) -> frozenset[str]:
    if settings.allowed_symbols is not None:
        return frozenset(settings.allowed_symbols)

    import json
    import os

    path = settings.symbols_source
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        symbols = _extract_symbols_from_dataset_manifest(manifest)
        if symbols:
            return frozenset(symbols)
        raise ValueError(
            f"{path}: в файле нет полного списка инструментов "
            "(ключи symbols/instruments/tools отсутствуют либо это счётчик, "
            "а не список имён). Аудиторский dataset-manifest.json содержит "
            "числа и подмножество имён, поэтому не годится как allowlist. "
            "Задайте ALLOWED_SYMBOLS в окружении явным списком."
        )

    raise ValueError(
        "Неизвестно, какие инструменты допустимы: нет ALLOWED_SYMBOLS в env и "
        f"нет файла {settings.symbols_source}."
    )


def _extract_symbols_from_dataset_manifest(manifest: dict[str, Any]) -> list[str]:
    for key in ("symbols", "instruments", "tools"):
        value = manifest.get(key)
        if isinstance(value, list):
            return [str(v) for v in value]
        if isinstance(value, dict):
            return [str(k) for k in value.keys()]

    collected: list[str] = []
    files = manifest.get("files")
    if isinstance(files, list):
        for entry in files:
            if isinstance(entry, dict) and isinstance(entry.get("symbols"), list):
                collected.extend(str(s) for s in entry["symbols"])
    return sorted(set(collected))


def validate_envelope_level(envelope: Any, ctx: ValidationContext) -> None:
    if envelope.timeframe != ctx.timeframe:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR,
            Reason.SCHEMA_BAD_TIMEFRAME,
            {"expected": ctx.timeframe, "got": envelope.timeframe},
        )
    if envelope.lookbackSteps != ctx.lookback_steps:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR,
            Reason.SCHEMA_BAD_LOOKBACK,
            {"expected": ctx.lookback_steps, "got": envelope.lookbackSteps},
        )
    if tuple(envelope.featureColumns) != tuple(ctx.feature_columns):
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR,
            Reason.SCHEMA_COLUMN_ORDER,
            {"expected": list(ctx.feature_columns), "got": list(envelope.featureColumns)},
        )


def validate_window(item: WindowItem, ctx: ValidationContext) -> ValidatedWindow:

    array = _check_rows_and_warmup(item, ctx)

    _check_finite(item, array)

    _check_bounds(item, ctx, row_count=array.shape[0])

    _check_symbol(item, ctx)

    timestamps = _check_grid(item, ctx)

    _check_explicit_bar_flags(item)

    _check_freshness(item, ctx)

    _check_ohlcv(item, array)

    _check_bar_metadata_presence(item, ctx)

    return ValidatedWindow(
        symbol=item.symbol,
        array=array,
        window_start_ms=int(item.windowStartTimestamp),
        window_end_ms=int(item.windowEndTimestamp),
        num_points=ctx.lookback_steps,
        timestamps=timestamps,
    )


def _check_rows_and_warmup(item: WindowItem, ctx: ValidationContext) -> np.ndarray:
    feats = item.features
    if not isinstance(feats, (list, tuple)):
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE,
            {"why": "features не является списком", "got_type": type(feats).__name__},
        )

    for i, row in enumerate(feats):
        if not isinstance(row, (list, tuple)):
            raise WindowRejected(
                WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE,
                {"why": "строка не является списком", "row": i, "got_type": type(row).__name__},
            )
        if len(row) != len(ctx.feature_columns):
            raise WindowRejected(
                WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE,
                {"why": "неверное число колонок в строке", "row": i,
                 "expected_cols": len(ctx.feature_columns), "got_cols": len(row)},
            )
        for j, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise WindowRejected(
                    WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_DTYPE,
                    {"why": "нечисловое значение", "row": i, "col": j,
                     "column_name": ctx.feature_columns[j], "got_type": type(v).__name__},
                )

    rows = len(feats)
    if rows < ctx.lookback_steps:
        raise WindowRejected(
            WindowStatus.WARMUP, Reason.WARMUP_INSUFFICIENT_HISTORY,
            {"why": "истории меньше 64 закрытых баров", "available_bars": rows,
             "required_bars": ctx.lookback_steps},
        )
    if rows > ctx.lookback_steps:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE,
            {"why": "строк больше, чем размер окна", "expected_rows": ctx.lookback_steps,
             "got_rows": rows},
        )

    try:
        array = np.asarray(feats, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_DTYPE,
            {"why": "не удалось привести к float64"},
        ) from exc

    if array.shape != (ctx.lookback_steps, len(ctx.feature_columns)):
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_SHAPE,
            {"why": "итоговая форма не совпала", "expected": [ctx.lookback_steps, 6],
             "got": list(array.shape)},
        )
    return array


def _check_finite(item: WindowItem, array: np.ndarray) -> None:
    bad = ~np.isfinite(array)
    if not bad.any():
        return
    rows, cols = np.nonzero(bad)
    first_row, first_col = int(rows[0]), int(cols[0])
    raise WindowRejected(
        WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_NON_FINITE,
        {"why": "есть неконечные значения", "count": int(bad.sum()),
         "first_row": first_row, "first_col": first_col,
         "column_name": FEATURE_COLUMNS[first_col],
         "value": str(float(array[first_row, first_col]))},
    )


def _check_bounds(item: WindowItem, ctx: ValidationContext, row_count: int) -> None:
    if item.numPoints is not None and item.numPoints != row_count:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_POINT_COUNT_MISMATCH,
            {"why": "numPoints не совпало с числом строк features",
             "numPoints": item.numPoints, "actual_rows": row_count},
        )
    if item.numPoints is None:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_POINT_COUNT_MISMATCH,
            {"why": "numPoints отсутствует"},
        )
    if item.windowStartTimestamp is None or item.windowEndTimestamp is None:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_WINDOW_BOUNDS,
            {"why": "границы окна отсутствуют"},
        )
    start, end = int(item.windowStartTimestamp), int(item.windowEndTimestamp)
    if start <= 0 or end <= 0:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_TIMESTAMP,
            {"why": "timestamp должен быть положительным Unix ms UTC",
             "start": start, "end": end},
        )
    if end < start:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_WINDOW_BOUNDS,
            {"why": "конец окна раньше начала", "start": start, "end": end},
        )


def _check_symbol(item: WindowItem, ctx: ValidationContext) -> None:
    sym = item.symbol
    if not isinstance(sym, str) or sym.strip() == "":
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_UNKNOWN_SYMBOL,
            {"why": "symbol пустой или не строка"},
        )
    if sym not in ctx.allowed_symbols:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_UNKNOWN_SYMBOL,
            {"why": "инструмент не входит в согласованный список", "symbol": sym},
        )


def _check_grid(item: WindowItem, ctx: ValidationContext) -> tuple[int, ...] | None:
    start = int(item.windowStartTimestamp)
    end = int(item.windowEndTimestamp)
    n = ctx.lookback_steps

    ts = item.timestamps
    if ts is None:
        if ctx.require_explicit_timestamps:
            raise WindowRejected(
                WindowStatus.INCOMPLETE, Reason.TIMESTAMPS_MISSING,
                {"why": "явные времена точек обязательны, а окно может быть "
                        "несвязным; восстанавливать их арифметически запрещено"},
            )
        expected_end = start + (n - 1) * MINUTE_MS
        if end != expected_end:
            raise WindowRejected(
                WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_WINDOW_BOUNDS,
                {"why": "границы окна не соответствуют минутной сетке",
                 "expected_end": expected_end, "got_end": end},
            )
        return None

    if not isinstance(ts, (list, tuple)):
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_DTYPE,
            {"why": "timestamps должен быть списком целых"},
        )
    if len(ts) != n:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_POINT_COUNT_MISMATCH,
            {"why": "число временных меток не совпало с числом точек",
             "expected": n, "got": len(ts)},
        )
    for v in ts:
        if isinstance(v, bool) or not isinstance(v, int):
            raise WindowRejected(
                WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_TIMESTAMP,
                {"why": "времена должны быть целыми Unix ms"},
            )

    times = tuple(int(v) for v in ts)
    if times[0] != start or times[-1] != end:
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_WINDOW_BOUNDS,
            {"why": "windowStart/End не совпадают с первой и последней точкой",
             "expected_first": times[0], "expected_last": times[-1],
             "declared_start": start, "declared_end": end},
        )

    for i in range(1, n):
        delta = times[i] - times[i - 1]
        if delta == 0:
            raise WindowRejected(
                WindowStatus.GAP, Reason.GAP_DUPLICATE,
                {"why": "повторяющийся timestamp", "index": i, "timestamp": times[i]},
            )
        if delta < 0:
            raise WindowRejected(
                WindowStatus.GAP, Reason.GAP_NON_MONOTONIC,
                {"why": "времена идут не по возрастанию", "index": i,
                 "prev": times[i - 1], "curr": times[i]},
            )
        if delta != MINUTE_MS:
            raise WindowRejected(
                WindowStatus.GAP, Reason.GAP_STEP_MISMATCH,
                {"why": "шаг сетки не равен минуте", "index": i,
                 "prev": times[i - 1], "curr": times[i], "delta_ms": delta},
            )
    return times


def window_available_at(item: WindowItem, ctx: ValidationContext) -> int:
    return int(item.windowEndTimestamp) + MINUTE_MS + ctx.rd_lag_ms


def _check_freshness(item: WindowItem, ctx: ValidationContext) -> None:
    ready_at = window_available_at(item, ctx)

    if ready_at > ctx.now_ms + ctx.clock_skew_ms:
        raise WindowRejected(
            WindowStatus.STALE, Reason.STALE_FUTURE_TIMESTAMP,
            {"why": "окно ещё не доступно: момент его готовности в будущем",
             "ready_at": ready_at, "now": ctx.now_ms, "skew_ms": ctx.clock_skew_ms,
             "rd_lag_ms": ctx.rd_lag_ms},
        )

    if ctx.max_window_age_ms is None:
        raise WindowRejected(
            WindowStatus.STALE, Reason.STALE_THRESHOLD_UNCONFIGURED,
            {"why": "порог свежести не задан — отказываем вместо бесконечного допуска"},
        )

    age = ctx.now_ms - int(item.windowEndTimestamp)
    if age > ctx.max_window_age_ms:
        raise WindowRejected(
            WindowStatus.STALE, Reason.STALE_AGE_EXCEEDED,
            {"why": "окно старше порога устаревания (отсчёт от метки последней точки)",
             "age_ms": age, "max_age_ms": ctx.max_window_age_ms,
             "window_end": int(item.windowEndTimestamp), "ready_at": ready_at},
        )


def check_envelope_freshness(generated_at: int, ctx: ValidationContext) -> None:
    if ctx.max_window_age_ms is None:
        return
    age = ctx.now_ms - generated_at
    if age > ctx.max_window_age_ms:
        raise WindowRejected(
            WindowStatus.STALE, Reason.STALE_ENVELOPE_GENERATED_AT,
            {"why": "envelope создан слишком давно", "age_ms": age,
             "max_age_ms": ctx.max_window_age_ms, "generatedAt": generated_at},
        )
    if generated_at > ctx.now_ms + ctx.clock_skew_ms:
        raise WindowRejected(
            WindowStatus.STALE, Reason.STALE_FUTURE_TIMESTAMP,
            {"why": "generatedAt из будущего", "generatedAt": generated_at,
             "now": ctx.now_ms},
        )


def _check_ohlcv(item: WindowItem, array: np.ndarray) -> None:
    o = array[:, IDX_OPEN]
    h = array[:, IDX_HIGH]
    lo = array[:, IDX_LOW]
    c = array[:, IDX_CLOSE]
    v = array[:, IDX_VOLUME]

    bad_high = (h < np.maximum(o, c) - 1e-12) | (h < lo - 1e-12)
    if bad_high.any():
        i = int(np.nonzero(bad_high)[0][0])
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_OHLC_INCONSISTENT,
            {"why": "high меньше max(open, close) или меньше low", "row": i,
             "open": float(o[i]), "high": float(h[i]), "low": float(lo[i]),
             "close": float(c[i])},
        )

    bad_low = (lo > np.minimum(o, c) + 1e-12)
    if bad_low.any():
        i = int(np.nonzero(bad_low)[0][0])
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_OHLC_INCONSISTENT,
            {"why": "low больше min(open, close)", "row": i,
             "open": float(o[i]), "high": float(h[i]), "low": float(lo[i]),
             "close": float(c[i])},
        )

    prices = array[:, [IDX_OPEN, IDX_HIGH, IDX_LOW, IDX_CLOSE]]
    if (prices <= 0).any():
        rows, cols = np.nonzero(prices <= 0)
        i, j = int(rows[0]), int(cols[0])
        col_names = ("open", "high", "low", "close")
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_NON_POSITIVE_PRICE,
            {"why": "неположительная цена", "row": i, "column": col_names[j],
             "value": float(prices[i, j])},
        )

    if (v < 0).any():
        i = int(np.nonzero(v < 0)[0][0])
        raise WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_NEGATIVE_VOLUME,
            {"why": "отрицательный объём", "row": i, "value": float(v[i])},
        )


def _check_explicit_bar_flags(item: WindowItem) -> None:
    if item.lastBarClosed is False:
        raise WindowRejected(
            WindowStatus.INCOMPLETE, Reason.BAR_NOT_CLOSED,
            {"why": "последний бар окна не закрыт (явный сигнал источника)"},
        )
    if item.lastBarComplete is False:
        raise WindowRejected(
            WindowStatus.INCOMPLETE, Reason.BAR_INCOMPLETE,
            {"why": "последний бар неполный (явный сигнал источника)"},
        )


def _check_bar_metadata_presence(item: WindowItem, ctx: ValidationContext) -> None:
    if ctx.require_closed_confirmation and item.lastBarClosed is None:
        raise WindowRejected(
            WindowStatus.INCOMPLETE, Reason.METADATA_MISSING,
            {"why": "нет подтверждения закрытости последнего бара",
             "hint": "передавать lastBarClosed в метаданных окна или отключить REQUIRE_CLOSED_CONFIRMATION"},
        )


@dataclass
class EnvelopeValidationOutcome:

    validated: list[tuple[int, ValidatedWindow]] = field(default_factory=list)
    rejected: list[tuple[int, WindowRejected]] = field(default_factory=list)
    envelope_rejected: WindowRejected | None = None


def validate_envelope(envelope: Any, ctx: ValidationContext) -> EnvelopeValidationOutcome:
    outcome = EnvelopeValidationOutcome()

    if not getattr(envelope, "items", None):
        outcome.envelope_rejected = WindowRejected(
            WindowStatus.SCHEMA_ERROR, Reason.ITEMS_EMPTY,
            {"why": "envelope не содержит окон; искусственный сигнал не создаётся"},
        )
        return outcome

    try:
        validate_envelope_level(envelope, ctx)
        check_envelope_freshness(int(envelope.generatedAt), ctx)
    except WindowRejected as exc:
        outcome.envelope_rejected = exc
        for idx, item in enumerate(envelope.items):
            outcome.rejected.append((idx, exc))
        return outcome

    for idx, item in enumerate(envelope.items):
        try:
            outcome.validated.append((idx, validate_window(item, ctx)))
        except WindowRejected as exc:
            outcome.rejected.append((idx, exc))

    return outcome
