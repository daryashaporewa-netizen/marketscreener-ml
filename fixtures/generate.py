
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from src.service.schemas import (
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    MINUTE_MS,
    TIMEFRAME,
    SCHEMA_VERSION,
)

SEED = 20261211
FIXTURES_DIR = os.path.dirname(os.path.abspath(__file__))

SYMBOLS = ("SYNTH-A", "SYNTH-B", "SYNTH-C", "SYNTH-D", "SYNTH-E")

BASE_TS = 1_769_999_900_000

NOW_MS = BASE_TS + LOOKBACK_STEPS * MINUTE_MS + 10_000


def _make_rows(n: int, trend: str, rng: np.random.Generator) -> list[list[float]]:
    rows: list[list[float]] = []
    price = 100.0
    rd = 50.0
    for _ in range(n):
        if trend == "up":
            delta = 0.02 + float(rng.normal(0, 0.005))
        elif trend == "down":
            delta = -0.02 + float(rng.normal(0, 0.005))
        elif trend == "flat":
            delta = float(rng.normal(0, 0.002))
        else:
            delta = float(rng.normal(0, 0.05))
        o = price
        c = max(0.01, price + delta)
        hi = max(o, c) + abs(float(rng.normal(0, 0.01)))
        lo = min(o, c) - abs(float(rng.normal(0, 0.01)))
        lo = max(0.01, lo)
        vol = float(rng.integers(100, 5000))
        rd = rd + float(rng.normal(0, 0.5))
        rows.append([round(rd, 6), round(o, 6), round(hi, 6), round(lo, 6),
                     round(c, 6), round(vol, 2)])
        price = c
    return rows


def _timestamps(n: int, start: int) -> list[int]:
    return [start + i * MINUTE_MS for i in range(n)]


def _full_window(symbol: str, trend: str, rng: np.random.Generator, *,
                 start_ts: int = BASE_TS, generated_at: int | None = None,
                 closed: bool = True) -> dict[str, Any]:
    rows = _make_rows(LOOKBACK_STEPS, trend, rng)
    ts = _timestamps(LOOKBACK_STEPS, start_ts)
    end_ts = ts[-1]
    available_at = end_ts + MINUTE_MS
    return {
        "schema_version": SCHEMA_VERSION,
        "timeframe": TIMEFRAME,
        "lookbackSteps": LOOKBACK_STEPS,
        "featureColumns": list(FEATURE_COLUMNS),
        "generatedAt": generated_at if generated_at is not None else available_at + 5_000,
        "items": [{
            "symbol": symbol,
            "numPoints": LOOKBACK_STEPS,
            "windowStartTimestamp": ts[0],
            "windowEndTimestamp": end_ts,
            "features": rows,
            "timestamps": ts,
            "lastBarClosed": closed,
            "lastBarComplete": True,
        }],
    }


def build_fixtures() -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(SEED)
    out: dict[str, dict[str, Any]] = {}

    def add(name: str, status: str, reason: str, payload: dict[str, Any], note: str,
            expect_state: int | None = None) -> None:
        out[name] = {
            "expected_status": status,
            "expected_reason": reason,
            "expect_state": expect_state,
            "description": note,
            "payload": payload,
        }

    add("ready_up_a.json", "READY", "MODEL_PREDICTION|STUB_DETERMINISTIC|PLACEHOLDER_NOT_TRADING_MODEL",
        _full_window(SYMBOLS[0], "up", rng), "Готовое растущее окно")
    add("ready_down_b.json", "READY", "MODEL_PREDICTION|STUB_DETERMINISTIC|PLACEHOLDER_NOT_TRADING_MODEL",
        _full_window(SYMBOLS[1], "down", rng), "Готовое падающее окно")
    add("ready_flat_c.json", "READY", "MODEL_PREDICTION|STUB_DETERMINISTIC|PLACEHOLDER_NOT_TRADING_MODEL",
        _full_window(SYMBOLS[2], "flat", rng), "Готовое боковое окно")

    warm = _full_window(SYMBOLS[0], "up", rng)
    warm["items"][0]["features"] = warm["items"][0]["features"][:40]
    warm["items"][0]["numPoints"] = 40
    warm["items"][0]["timestamps"] = warm["items"][0]["timestamps"][:40]
    warm["items"][0]["windowEndTimestamp"] = warm["items"][0]["timestamps"][-1]
    add("warmup_short_history.json", "WARMUP", "WARMUP_INSUFFICIENT_HISTORY", warm,
        "Истории меньше 64 баров")

    stale = _full_window(SYMBOLS[0], "up", rng,
                         start_ts=BASE_TS - 10_000_000, generated_at=NOW_MS)
    add("stale_old_window.json", "STALE", "STALE_AGE_EXCEEDED", stale,
        "Окно старше порога свежести (конверт свежий, данные нет)")

    future = _full_window(SYMBOLS[0], "up", rng,
                          start_ts=BASE_TS + 10_000_000, generated_at=NOW_MS)
    add("stale_future_window.json", "STALE", "STALE_FUTURE_TIMESTAMP", future,
        "Окно ещё не доступно: момент его готовности в будущем")

    gap = _full_window(SYMBOLS[0], "up", rng)
    ts = gap["items"][0]["timestamps"]
    ts[30] = ts[29] + 5 * MINUTE_MS
    gap["items"][0]["timestamps"] = ts
    gap["items"][0]["windowEndTimestamp"] = ts[-1]
    add("gap_missing_minute.json", "GAP", "GAP_STEP_MISMATCH", gap,
        "Пропуск минуты внутри окна")

    dup = _full_window(SYMBOLS[0], "up", rng)
    ts = dup["items"][0]["timestamps"]
    ts[10] = ts[9]
    dup["items"][0]["timestamps"] = ts
    add("duplicate_point.json", "GAP", "GAP_DUPLICATE", dup, "Повторяющийся timestamp")

    nonmono = _full_window(SYMBOLS[0], "up", rng)
    ts = nonmono["items"][0]["timestamps"]
    ts[6] = ts[4]
    nonmono["items"][0]["timestamps"] = ts
    add("gap_non_monotonic.json", "GAP", "GAP_NON_MONOTONIC", nonmono,
        "Времена идут не по возрастанию")

    unclosed = _full_window(SYMBOLS[0], "up", rng, closed=False)
    add("bar_unclosed_last.json", "INCOMPLETE", "BAR_NOT_CLOSED", unclosed,
        "Последний бар не закрыт")

    nometa = _full_window(SYMBOLS[0], "up", rng)
    nometa["items"][0]["lastBarClosed"] = None
    add("metadata_missing.json", "INCOMPLETE", "METADATA_MISSING", nometa,
        "Нет подтверждения закрытости (при require_closed_confirmation=true)")

    badshape = _full_window(SYMBOLS[0], "up", rng)
    badshape["items"][0]["features"].append(badshape["items"][0]["features"][-1])
    badshape["items"][0]["numPoints"] = LOOKBACK_STEPS + 1
    add("schema_bad_shape_65rows.json", "SCHEMA_ERROR", "SCHEMA_BAD_SHAPE", badshape,
        "65 строк вместо 64")

    badcols = _full_window(SYMBOLS[0], "up", rng)
    badcols["items"][0]["features"] = [r[:5] for r in badcols["items"][0]["features"]]
    add("schema_bad_shape_5cols.json", "SCHEMA_ERROR", "SCHEMA_BAD_SHAPE", badcols,
        "5 колонок вместо 6")

    badorder = _full_window(SYMBOLS[0], "up", rng)
    badorder["featureColumns"] = list(FEATURE_COLUMNS[::-1])
    add("schema_column_order.json", "SCHEMA_ERROR", "SCHEMA_COLUMN_ORDER", badorder,
        "Колонки в обратном порядке")

    nan = _full_window(SYMBOLS[0], "up", rng)
    nan["items"][0]["features"][20][4] = float("nan")
    add("schema_nonfinite_nan.json", "SCHEMA_ERROR", "SCHEMA_NON_FINITE", nan,
        "NaN в close")

    inf = _full_window(SYMBOLS[0], "up", rng)
    inf["items"][0]["features"][5][2] = float("inf")
    add("schema_nonfinite_inf.json", "SCHEMA_ERROR", "SCHEMA_NON_FINITE", inf,
        "inf в high")

    dtype = _full_window(SYMBOLS[0], "up", rng)
    dtype["items"][0]["features"][3][1] = "abc"
    add("schema_bad_dtype.json", "SCHEMA_ERROR", "SCHEMA_BAD_DTYPE", dtype,
        "строка вместо числа в open")

    unknown = _full_window("SYNTH-UNKNOWN", "up", rng)
    add("schema_unknown_symbol.json", "SCHEMA_ERROR", "SCHEMA_UNKNOWN_SYMBOL", unknown,
        "Инструмент не из списка")

    badtf = _full_window(SYMBOLS[0], "up", rng)
    badtf["timeframe"] = "5m"
    add("schema_bad_timeframe.json", "SCHEMA_ERROR", "SCHEMA_BAD_TIMEFRAME", badtf,
        "timeframe не 1m")

    badlb = _full_window(SYMBOLS[0], "up", rng)
    badlb["lookbackSteps"] = 32
    add("schema_bad_lookback.json", "SCHEMA_ERROR", "SCHEMA_BAD_LOOKBACK", badlb,
        "lookbackSteps не 64")

    ohlc = _full_window(SYMBOLS[0], "up", rng)
    ohlc["items"][0]["features"][12][2] = ohlc["items"][0]["features"][12][4] - 1.0
    add("schema_ohlc_inconsistent.json", "SCHEMA_ERROR", "SCHEMA_OHLC_INCONSISTENT", ohlc,
        "high меньше close")

    negprice = _full_window(SYMBOLS[0], "up", rng)
    for col in (1, 2, 3, 4):
        negprice["items"][0]["features"][8][col] = 0.0
    add("schema_non_positive_price.json", "SCHEMA_ERROR", "SCHEMA_NON_POSITIVE_PRICE", negprice,
        "нулевая цена")

    negvol = _full_window(SYMBOLS[0], "up", rng)
    negvol["items"][0]["features"][7][5] = -5.0
    add("schema_negative_volume.json", "SCHEMA_ERROR", "SCHEMA_NEGATIVE_VOLUME", negvol,
        "отрицательный объём")

    cnt = _full_window(SYMBOLS[0], "up", rng)
    cnt["items"][0]["numPoints"] = 50
    add("schema_point_count.json", "SCHEMA_ERROR", "SCHEMA_POINT_COUNT_MISMATCH", cnt,
        "numPoints=50 при 64 строках")

    bounds = _full_window(SYMBOLS[0], "up", rng)
    bounds["items"][0]["windowEndTimestamp"] += 123
    add("schema_window_bounds.json", "SCHEMA_ERROR", "SCHEMA_WINDOW_BOUNDS", bounds,
        "windowEnd не совпал с последней точкой")

    empty = _full_window(SYMBOLS[0], "up", rng)
    empty["items"] = []
    add("empty_items.json", "SCHEMA_ERROR", "ITEMS_EMPTY", empty, "Пустой список окон")

    mixed = _full_window(SYMBOLS[0], "up", rng)
    warm_item = mixed["items"][0].copy()
    warm_item = json.loads(json.dumps(mixed["items"][0]))
    warm_item["features"] = warm_item["features"][:30]
    warm_item["numPoints"] = 30
    warm_item["timestamps"] = warm_item["timestamps"][:30]
    warm_item["windowEndTimestamp"] = warm_item["timestamps"][-1]
    gap_item = json.loads(json.dumps(mixed["items"][0]))
    gts = gap_item["timestamps"]
    gts[20] = gts[19] + 3 * MINUTE_MS
    gap_item["timestamps"] = gts
    gap_item["windowEndTimestamp"] = gts[-1]
    mixed["items"] = [json.loads(json.dumps(mixed["items"][0])), warm_item, gap_item]
    mixed["generatedAt"] = mixed["items"][0]["windowEndTimestamp"] + 5_000
    add("mixed_envelope.json", "MIXED", "PER_ITEM", mixed,
        "Три элемента: READY, WARMUP, GAP — у каждого свой статус")

    return out


def write_fixtures() -> str:
    fixtures = build_fixtures()
    index: dict[str, Any] = {"generator_seed": SEED, "schema_version": SCHEMA_VERSION,
                             "symbols": list(SYMBOLS), "files": {}}
    for name, meta in fixtures.items():
        path = os.path.join(FIXTURES_DIR, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(meta["payload"], fh, ensure_ascii=False, indent=2)
        index["files"][name] = {
            "expected_status": meta["expected_status"],
            "expected_reason": meta["expected_reason"],
            "expect_state": meta["expect_state"],
            "description": meta["description"],
        }
    manifest_path = os.path.join(FIXTURES_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)
    return manifest_path


if __name__ == "__main__":
    mp = write_fixtures()
    n = len(build_fixtures())
    print(f"Записано {n} fixtures + индекс: {mp}")
