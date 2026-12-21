
from __future__ import annotations

import numpy as np
import pytest

from src.service import schemas
from src.service.predictor_stub import StubDirectionPredictor
from src.service.schemas import (
    CLASS_NAMES,
    CODE_TO_CLASS,
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    Reason,
    WindowStatus,
    DirectionPrediction,
    ItemResult,
    WindowEnvelope,
    WindowItem,
    failure_result,
    make_idempotency_key,
)


pytestmark = [pytest.mark.contract, pytest.mark.unit]


def test_feature_columns_canon():
    assert FEATURE_COLUMNS == ("rd_value", "open", "high", "low", "close", "volume")
    assert LOOKBACK_STEPS == 64
    assert schemas.TIMEFRAME == "1m"


def test_class_mapping_roundtrip():
    for name, code in schemas.CLASS_TO_CODE.items():
        assert CODE_TO_CLASS[code] == name
    assert set(schemas.CLASS_TO_CODE) == set(CLASS_NAMES)


def test_envelope_parses_valid():
    env = WindowEnvelope(
        generatedAt=1,
        items=[WindowItem(symbol="S", numPoints=64,
                          windowStartTimestamp=10, windowEndTimestamp=20,
                          features=[[0.0] * 6 for _ in range(64)])],
    )
    assert env.items[0].symbol == "S"
    env2 = WindowEnvelope(generatedAt=1,
                          items=[WindowItem(symbol="S", features="мусор")])
    assert env2.items[0].features == "мусор"


def test_idempotency_key_stable_and_sensitive():
    k1 = make_idempotency_key("A", "1m", 100, "m-v1")
    k2 = make_idempotency_key("A", "1m", 100, "m-v1")
    assert k1 == k2
    assert make_idempotency_key("B", "1m", 100, "m-v1") != k1
    assert make_idempotency_key("A", "1m", 101, "m-v1") != k1
    assert make_idempotency_key("A", "1m", 100, "m-v2") != k1
    assert "|" in k1


def test_prediction_self_consistent_ok():
    p = DirectionPrediction(state=1, confidence=0.6,
                            probabilities={"SELL_HOLD": 0.2, "NEUTRAL": 0.2, "BUY_HOLD": 0.6},
                            reason=Reason.MODEL_PREDICTION)
    p.check_self_consistent()


def test_prediction_rejects_nonfinite_probs():
    import math

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            DirectionPrediction(
                state=1, confidence=0.6,
                probabilities={"SELL_HOLD": 0.2, "NEUTRAL": bad, "BUY_HOLD": 0.6},
                reason="x",
            ).check_self_consistent()
    with pytest.raises(ValueError):
        DirectionPrediction(
            state=1, confidence=float("nan"),
            probabilities={"SELL_HOLD": 0.2, "NEUTRAL": 0.2, "BUY_HOLD": 0.6},
            reason="x",
        ).check_self_consistent()
    assert math.isfinite(0.5)


def test_prediction_rejects_bad_states_and_probs():
    with pytest.raises(ValueError):
        DirectionPrediction(state=2, confidence=0.6,
                            probabilities={"SELL_HOLD": 0.2, "NEUTRAL": 0.2, "BUY_HOLD": 0.6},
                            reason="x").check_self_consistent()
    with pytest.raises(ValueError):
        DirectionPrediction(state=1, confidence=0.6,
                            probabilities={"SELL_HOLD": 0.5, "NEUTRAL": 0.5, "BUY_HOLD": 0.5},
                            reason="x").check_self_consistent()
    with pytest.raises(ValueError):
        DirectionPrediction(state=0, confidence=0.9,
                            probabilities={"SELL_HOLD": 0.1, "NEUTRAL": 0.8, "BUY_HOLD": 0.1},
                            reason="x").check_self_consistent()


def test_failure_result_never_carries_prediction():
    r = failure_result(WindowStatus.WARMUP, Reason.WARMUP_INSUFFICIENT_HISTORY)
    r.assert_no_prediction()
    assert r.state is None and r.confidence is None and r.probabilities is None


def test_item_result_assert_catches_leak():
    r = ItemResult(status=WindowStatus.STALE, reason="x", state=0)
    with pytest.raises(AssertionError):
        r.assert_no_prediction()


def test_stub_predictor_is_explicitly_test():
    stub = StubDirectionPredictor("internal-1m/1")
    assert stub.model_version == "stub-1"
    win = np.zeros((64, 6), dtype=np.float64)
    win[:, schemas.IDX_CLOSE] = np.linspace(1, 2, 64)
    win[:, schemas.IDX_OPEN] = np.linspace(1, 2, 64) - 0.01
    pred = stub.predict(win)
    assert pred.reason.startswith("STUB_")
    assert pred.state in (-1, 0, 1)
    pred.check_self_consistent()
