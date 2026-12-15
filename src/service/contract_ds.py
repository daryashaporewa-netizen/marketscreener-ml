
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.service.schemas import (
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    MINUTE_MS,
    TIMEFRAME,
    Reason,
    WindowItem,
    WindowStatus,
)

EXTERNAL_CONTRACT_VERSION = "model-window-64x6-v1"


_SOURCE_REASON_MAP: dict[str, tuple[WindowStatus, str]] = {
    "not_enough_points": (WindowStatus.WARMUP, Reason.WARMUP_INSUFFICIENT_HISTORY),
    "gap_detected": (WindowStatus.GAP, Reason.GAP_STEP_MISMATCH),
    "stale_data": (WindowStatus.STALE, Reason.STALE_AGE_EXCEEDED),
    "missing_joined_rows": (WindowStatus.INCOMPLETE, Reason.METADATA_MISSING),
}


class ExternalItem(BaseModel):

    model_config = ConfigDict(extra="ignore")

    symbol: str
    state: str | None = None
    reason: str | None = None
    pointsCollected: int | None = None
    expectedPoints: int | None = None
    windowStartTimestamp: int | None = None
    windowEndTimestamp: int | None = None
    features: Any = None


class ExternalEnvelope(BaseModel):

    model_config = ConfigDict(extra="ignore")

    contractVersion: str | None = None
    timeframe: str | None = None
    lookbackSteps: int | None = None
    featureColumns: list[str] | None = None
    generatedAt: int | None = None
    items: list[ExternalItem] = Field(default_factory=list)


@dataclass
class TranslatedItem:

    index: int
    symbol: str | None = None
    item: WindowItem | None = None
    source_status: WindowStatus | None = None
    source_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TranslationResult:
    envelope_ok: bool
    envelope_status: WindowStatus | None = None
    envelope_reason: str | None = None
    envelope_details: dict[str, Any] = field(default_factory=dict)
    items: list[TranslatedItem] = field(default_factory=list)


def _reject_envelope(status: WindowStatus, reason: str, **details: Any) -> TranslationResult:
    return TranslationResult(
        envelope_ok=False, envelope_status=status, envelope_reason=reason,
        envelope_details=details,
    )


def parse(raw: Any) -> ExternalEnvelope | None:
    try:
        return ExternalEnvelope.model_validate(raw)
    except ValidationError:
        return None


def translate(envelope: ExternalEnvelope, *, trust_source_ready: bool = True) -> TranslationResult:
    if envelope.contractVersion != EXTERNAL_CONTRACT_VERSION:
        return _reject_envelope(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_TIMEFRAME,
            why="версия внешнего DS-контракта не поддерживается",
            expected=EXTERNAL_CONTRACT_VERSION, got=envelope.contractVersion,
        )
    if envelope.timeframe not in (None, TIMEFRAME):
        return _reject_envelope(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_TIMEFRAME,
            expected=TIMEFRAME, got=envelope.timeframe,
        )
    if envelope.lookbackSteps not in (None, LOOKBACK_STEPS):
        return _reject_envelope(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_BAD_LOOKBACK,
            expected=LOOKBACK_STEPS, got=envelope.lookbackSteps,
        )
    if envelope.featureColumns is not None and tuple(envelope.featureColumns) != FEATURE_COLUMNS:
        return _reject_envelope(
            WindowStatus.SCHEMA_ERROR, Reason.SCHEMA_COLUMN_ORDER,
            expected=list(FEATURE_COLUMNS), got=list(envelope.featureColumns),
        )
    if not envelope.items:
        return _reject_envelope(
            WindowStatus.SCHEMA_ERROR, Reason.ITEMS_EMPTY,
            why="внешний конверт не содержит окон; искусственный сигнал не создаётся",
        )

    result = TranslationResult(envelope_ok=True)
    for idx, ext in enumerate(envelope.items):
        result.items.append(_translate_item(idx, ext, envelope, trust_source_ready))
    return result


def _translate_item(idx: int, ext: ExternalItem, env: ExternalEnvelope,
                    trust_source_ready: bool = True) -> TranslatedItem:
    state_str = (ext.state or "").strip()
    if state_str.upper() == "WARMUP":
        reason_str = (ext.reason or "").strip()
        status, our_reason = _SOURCE_REASON_MAP.get(
            reason_str, (WindowStatus.WARMUP, Reason.WARMUP_INSUFFICIENT_HISTORY)
        )
        return TranslatedItem(
            index=idx, symbol=ext.symbol,
            source_status=status, source_reason=our_reason,
            details={"source_state": state_str, "source_reason": reason_str or None},
        )
    if state_str and state_str.upper() != "READY":
        return TranslatedItem(
            index=idx, symbol=ext.symbol,
            source_status=WindowStatus.SCHEMA_ERROR,
            source_reason=Reason.SCHEMA_BAD_DTYPE,
            details={"why": "неизвестное значение внешнего state", "state": state_str},
        )

    collected = ext.pointsCollected
    expected = ext.expectedPoints
    if collected is None or expected is None:
        return TranslatedItem(
            index=idx, symbol=ext.symbol,
            source_status=WindowStatus.SCHEMA_ERROR,
            source_reason=Reason.SCHEMA_POINT_COUNT_MISMATCH,
            details={"why": "нет pointsCollected/expectedPoints"},
        )
    if collected != expected:
        return TranslatedItem(
            index=idx, symbol=ext.symbol,
            source_status=WindowStatus.WARMUP,
            source_reason=Reason.WARMUP_INSUFFICIENT_HISTORY,
            details={"pointsCollected": collected, "pointsExpected": expected},
        )

    timestamps = _derive_timestamps(ext, expected)
    closed = True if (trust_source_ready or not state_str) else None
    return TranslatedItem(
        index=idx,
        symbol=ext.symbol,
        item=WindowItem(
            symbol=ext.symbol,
            numPoints=collected,
            windowStartTimestamp=ext.windowStartTimestamp,
            windowEndTimestamp=ext.windowEndTimestamp,
            features=ext.features,
            timestamps=timestamps,
            lastBarClosed=closed,
            lastBarComplete=closed,
        ),
        details={"source_state": state_str or None, "source_reason": None},
    )


def _derive_timestamps(ext: ExternalItem, expected: int) -> list[int] | None:
    if ext.windowStartTimestamp is None or expected <= 0:
        return None
    start = int(ext.windowStartTimestamp)
    return [start + i * MINUTE_MS for i in range(expected)]


def to_internal(envelope: ExternalEnvelope):
    res = translate(envelope)
    return res, [t.item for t in res.items if t.item is not None]
