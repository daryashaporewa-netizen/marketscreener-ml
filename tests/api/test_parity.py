from __future__ import annotations

import importlib

import numpy as np
import pytest

from src.service.feature_builder import get_feature_builder
from src.service.model_loader import load_artifact
from src.service.predictor_real import RealDirectionPredictor
from src.service.schemas import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    Reason,
    WindowEnvelope,
)
from src.service.validation import ValidationContext, validate_envelope
from tests.api.conftest import NOW_MS, load_fixture

TOL = 1e-9
READY_FIXTURES = ("ready_up_a.json", "ready_down_b.json", "ready_flat_c.json")


def _load_model(settings):
    return load_artifact(settings.model_manifest, settings.artifact_dir)


def _validated_array(payload, settings, now_ms: int = NOW_MS) -> np.ndarray:
    ctx = ValidationContext.from_settings(settings, now_ms=now_ms)
    outcome = validate_envelope(WindowEnvelope.model_validate(payload), ctx)
    assert outcome.envelope_rejected is None
    assert not outcome.rejected, f"окно отклонено: {outcome.rejected}"
    return outcome.validated[0][1].array


def _offline(payload, settings, now_ms: int = NOW_MS):
    array = _validated_array(payload, settings, now_ms)
    predictor = RealDirectionPredictor(_load_model(settings), get_feature_builder(),
                                       settings.schema_version)
    return array, predictor, predictor.predict(array)


def _online(client, payload) -> dict:
    return client.post("/infer/direction", json=payload).json()["results"][0]


@pytest.mark.parametrize("name", READY_FIXTURES)
def test_online_matches_offline(name, real_client, real_settings):
    payload = load_fixture(name)
    array, _, off = _offline(payload, real_settings)

    assert array.shape == (LOOKBACK_STEPS, len(FEATURE_COLUMNS))

    on = _online(real_client, payload)
    assert on["status"] == "READY"
    assert on["state"] == off.state
    assert abs(on["confidence"] - off.confidence) <= TOL
    for cls in CLASS_NAMES:
        assert abs(on["probabilities"][cls] - off.probabilities[cls]) <= TOL
    assert on["reason"] == off.reason


@pytest.mark.parametrize("name", READY_FIXTURES)
def test_offline_probabilities_are_valid(name, real_settings):
    _, _, off = _offline(load_fixture(name), real_settings)
    assert sum(off.probabilities.values()) == pytest.approx(1.0, abs=TOL)
    assert all(0.0 <= v <= 1.0 for v in off.probabilities.values())
    assert off.state in (-1, 0, 1)
    off.check_self_consistent()


def test_wall_clock_does_not_change_prediction(real_settings):
    payload = load_fixture("ready_up_a.json")
    last_ts = payload["items"][0]["windowEndTimestamp"]
    issued = payload["generatedAt"]

    base = _offline(payload, real_settings, now_ms=max(issued, last_ts + 61_000))[2]
    later = _offline(payload, real_settings, now_ms=last_ts + 800_000)[2]

    assert base.state == later.state
    assert abs(base.confidence - later.confidence) <= TOL
    for cls in CLASS_NAMES:
        assert abs(base.probabilities[cls] - later.probabilities[cls]) <= TOL


def test_prediction_is_deterministic(real_settings):
    array, predictor, _ = _offline(load_fixture("ready_up_a.json"), real_settings)

    first = predictor.predict(array)
    second = predictor.predict(array)
    assert first.state == second.state
    assert first.confidence == second.confidence
    assert first.probabilities == second.probabilities


def test_placeholder_state_is_declared_not_hidden(real_settings):
    predictor = RealDirectionPredictor(_load_model(real_settings), get_feature_builder(),
                                       real_settings.schema_version)
    window = np.tile(np.arange(6.0) + 1.0, (LOOKBACK_STEPS, 1))

    if predictor.is_placeholder:
        assert predictor.predict(window).reason == Reason.PLACEHOLDER_NOT_TRADING_MODEL
    else:
        assert predictor.feature_schema_version != "placeholder-fs-0"


def test_shared_builder_is_used_when_present(monkeypatch):
    import sys

    module = type(sys)("src.features.builder")

    class _Fake:
        schema_version = "ml-fs-test"
        feature_names = tuple(f"f{i}" for i in range(12))
        is_placeholder = False

        def transform(self, window):
            return np.arange(12.0)

    module.build_feature_builder = lambda: _Fake()
    monkeypatch.setitem(sys.modules, "src.features", type(sys)("src.features"))
    monkeypatch.setitem(sys.modules, "src.features.builder", module)

    from src.service.feature_builder import load_shared_feature_builder
    shared = load_shared_feature_builder()
    assert shared is not None
    assert shared.schema_version == "ml-fs-test"
    assert shared.is_placeholder is False


@pytest.mark.skipif(
    importlib.util.find_spec("src.infer") is None,
    reason="нужен offline-вход роли ML (src/infer.py) — ждём выкладку ML-07",
)
@pytest.mark.parametrize("name", READY_FIXTURES)
def test_matches_ml_offline_entrypoint(name, real_client, real_settings):
    infer = importlib.import_module("src.infer")
    offline_predict = getattr(infer, "predict_window", None) or getattr(infer, "infer")

    payload = load_fixture(name)
    ref = offline_predict(_validated_array(payload, real_settings))

    on = _online(real_client, payload)
    assert on["status"] == "READY"
    assert on["state"] == int(ref["state"])
    assert abs(on["confidence"] - float(ref["confidence"])) <= TOL
    for cls in CLASS_NAMES:
        assert abs(on["probabilities"][cls] - float(ref["probabilities"][cls])) <= TOL
