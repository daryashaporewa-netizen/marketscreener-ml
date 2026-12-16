from __future__ import annotations

from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


FEATURE_COLUMNS: tuple[str, ...] = (
    "rd_value",
    "open",
    "high",
    "low",
    "close",
    "volume",
)

LOOKBACK_STEPS: int = 64
TIMEFRAME: str = "1m"
MINUTE_MS: int = 60_000

SCHEMA_VERSION: str = "internal-1m/1"

IDX_RD, IDX_OPEN, IDX_HIGH, IDX_LOW, IDX_CLOSE, IDX_VOLUME = range(6)

CLASS_TO_CODE: dict[str, int] = {"SELL_HOLD": -1, "NEUTRAL": 0, "BUY_HOLD": 1}
CODE_TO_CLASS: dict[int, str] = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
CLASS_NAMES: tuple[str, ...] = ("SELL_HOLD", "NEUTRAL", "BUY_HOLD")


class WindowStatus(str, Enum):

    READY = "READY"
    WARMUP = "WARMUP"
    STALE = "STALE"
    GAP = "GAP"
    INCOMPLETE = "INCOMPLETE"
    SCHEMA_ERROR = "SCHEMA_ERROR"
    MODEL_ERROR = "MODEL_ERROR"


class Reason:

    MODEL_PREDICTION = "MODEL_PREDICTION"
    STUB_DETERMINISTIC = "STUB_DETERMINISTIC"
    PLACEHOLDER_NOT_TRADING_MODEL = "PLACEHOLDER_NOT_TRADING_MODEL"

    WARMUP_INSUFFICIENT_HISTORY = "WARMUP_INSUFFICIENT_HISTORY"

    STALE_AGE_EXCEEDED = "STALE_AGE_EXCEEDED"
    STALE_FUTURE_TIMESTAMP = "STALE_FUTURE_TIMESTAMP"
    STALE_ENVELOPE_GENERATED_AT = "STALE_ENVELOPE_GENERATED_AT"
    STALE_THRESHOLD_UNCONFIGURED = "STALE_THRESHOLD_UNCONFIGURED"

    GAP_STEP_MISMATCH = "GAP_STEP_MISMATCH"
    GAP_NON_MONOTONIC = "GAP_NON_MONOTONIC"
    GAP_DUPLICATE = "GAP_DUPLICATE"
    GAP_WINDOW_BOUNDS_MISMATCH = "GAP_WINDOW_BOUNDS_MISMATCH"

    BAR_NOT_CLOSED = "BAR_NOT_CLOSED"
    BAR_INCOMPLETE = "BAR_INCOMPLETE"
    METADATA_MISSING = "METADATA_MISSING"
    TIMESTAMPS_MISSING = "TIMESTAMPS_MISSING"

    SCHEMA_BAD_SHAPE = "SCHEMA_BAD_SHAPE"
    SCHEMA_COLUMN_ORDER = "SCHEMA_COLUMN_ORDER"
    SCHEMA_NON_FINITE = "SCHEMA_NON_FINITE"
    SCHEMA_BAD_DTYPE = "SCHEMA_BAD_DTYPE"
    SCHEMA_POINT_COUNT_MISMATCH = "SCHEMA_POINT_COUNT_MISMATCH"
    SCHEMA_WINDOW_BOUNDS = "SCHEMA_WINDOW_BOUNDS"
    SCHEMA_UNKNOWN_SYMBOL = "SCHEMA_UNKNOWN_SYMBOL"
    SCHEMA_BAD_TIMEFRAME = "SCHEMA_BAD_TIMEFRAME"
    SCHEMA_BAD_LOOKBACK = "SCHEMA_BAD_LOOKBACK"
    SCHEMA_OHLC_INCONSISTENT = "SCHEMA_OHLC_INCONSISTENT"
    SCHEMA_NON_POSITIVE_PRICE = "SCHEMA_NON_POSITIVE_PRICE"
    SCHEMA_NEGATIVE_VOLUME = "SCHEMA_NEGATIVE_VOLUME"
    SCHEMA_BAD_TIMESTAMP = "SCHEMA_BAD_TIMESTAMP"
    SCHEMA_ENVELOPE_REJECTED = "SCHEMA_ENVELOPE_REJECTED"

    MODEL_MISSING = "MODEL_MISSING"
    MODEL_VERSION_MISMATCH = "MODEL_VERSION_MISMATCH"
    MODEL_CHECKSUM_MISMATCH = "MODEL_CHECKSUM_MISMATCH"
    MODEL_SCHEMA_INCOMPATIBLE = "MODEL_SCHEMA_INCOMPATIBLE"
    MODEL_FORMAT_UNSUPPORTED = "MODEL_FORMAT_UNSUPPORTED"
    MODEL_LOAD_FAILED = "MODEL_LOAD_FAILED"
    MODEL_PREDICT_FAILED = "MODEL_PREDICT_FAILED"
    MODEL_BAD_OUTPUT = "MODEL_BAD_OUTPUT"
    MODEL_STALE_FOR_DATA = "MODEL_STALE_FOR_DATA"

    INTERNAL_ERROR = "INTERNAL_ERROR"
    ITEMS_EMPTY = "ITEMS_EMPTY"


NON_READY_STATUSES: tuple[WindowStatus, ...] = (
    WindowStatus.WARMUP,
    WindowStatus.STALE,
    WindowStatus.GAP,
    WindowStatus.INCOMPLETE,
    WindowStatus.SCHEMA_ERROR,
    WindowStatus.MODEL_ERROR,
)


class WindowItem(BaseModel):

    model_config = ConfigDict(extra="forbid")

    symbol: str
    numPoints: int | None = None
    windowStartTimestamp: int | None = None
    windowEndTimestamp: int | None = None
    features: Any = None

    lastBarClosed: bool | None = None
    lastBarComplete: bool | None = None

    timestamps: list[int] | None = None

    state: int | None = None
    reason: str | None = None


class WindowEnvelope(BaseModel):

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    timeframe: str = TIMEFRAME
    lookbackSteps: int = LOOKBACK_STEPS
    featureColumns: list[str] = Field(default_factory=lambda: list(FEATURE_COLUMNS))
    generatedAt: int
    items: list[WindowItem] = Field(default_factory=list)


class DirectionPrediction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    state: int = Field(description="-1 | 0 | 1")
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    reason: str

    def check_self_consistent(self) -> None:
        import math

        if self.state not in CODE_TO_CLASS:
            raise ValueError(f"state вне {{-1,0,1}}: {self.state!r}")
        if set(self.probabilities) != set(CLASS_NAMES):
            raise ValueError(f"probabilities должен содержать ровно {CLASS_NAMES}")
        for name, p in self.probabilities.items():
            if not isinstance(p, (int, float)) or isinstance(p, bool):
                raise ValueError(f"вероятность {name} не число: {p!r}")
            if not math.isfinite(p):
                raise ValueError(f"вероятность {name} неконечная: {p!r}")
            if p < 0.0 or p > 1.0:
                raise ValueError(f"вероятность {name} вне [0,1]: {p}")
        if not math.isfinite(self.confidence):
            raise ValueError(f"confidence неконечная: {self.confidence!r}")
        total = sum(self.probabilities.values())
        if not math.isfinite(total) or abs(total - 1.0) > 1e-6:
            raise ValueError(f"сумма вероятностей {total} не равна 1")
        if abs(self.probabilities[CODE_TO_CLASS[self.state]] - self.confidence) > 1e-6:
            raise ValueError("confidence не равна вероятности предсказанного класса")


class DirectionPredictor(Protocol):

    model_version: str
    schema_version: str

    def predict(self, window: Any) -> DirectionPrediction: ...


class ItemResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    symbol: str | None = None
    timeframe: str = TIMEFRAME
    windowStartTimestamp: int | None = None
    windowEndTimestamp: int | None = None
    numPoints: int | None = None

    status: WindowStatus
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)

    state: int | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None

    schema_version: str = SCHEMA_VERSION
    feature_schema_version: str | None = None
    model_version: str | None = None
    label_definition_version: str | None = None
    dataset_manifest_hash: str | None = None

    processing_id: str | None = None
    idempotency_key: str | None = None
    generatedAt: int | None = None

    def assert_no_prediction(self) -> None:
        if self.status is WindowStatus.READY:
            return
        if self.state is not None or self.confidence is not None or self.probabilities is not None:
            raise AssertionError(
                f"статус {self.status.value} не должен нести прогноз, "
                f"но state={self.state}, confidence={self.confidence}"
            )


def make_idempotency_key(symbol: str, timeframe: str, window_end_ms: int, model_version: str) -> str:
    return f"{symbol}|{timeframe}|{int(window_end_ms)}|{model_version}"


def json_safe(obj: Any) -> Any:
    import math

    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return str(obj)
    return obj


def failure_result(
    status: WindowStatus,
    reason: str,
    *,
    symbol: str | None = None,
    window_start_ms: int | None = None,
    window_end_ms: int | None = None,
    num_points: int | None = None,
    details: dict[str, Any] | None = None,
    model_version: str | None = None,
    feature_schema_version: str | None = None,
    generated_at: int | None = None,
    processing_id: str | None = None,
) -> ItemResult:

    return ItemResult(
        symbol=symbol,
        windowStartTimestamp=window_start_ms,
        windowEndTimestamp=window_end_ms,
        numPoints=num_points,
        status=status,
        reason=reason,
        details=details or {},
        model_version=model_version,
        feature_schema_version=feature_schema_version,
        generatedAt=generated_at,
        processing_id=processing_id,
    )
