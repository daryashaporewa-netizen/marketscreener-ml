"""INT-05: сквозная проверка от fixture до mock receiver.

Разместить в tests/test_integration.py. Запуск из корня:
    python -m pytest tests/test_integration.py -v -rs

Тест E9 пропускается без разрешённого бинарного артефакта; такой
пропуск НЕ является доказательством приёмки INT-05.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.service.app import create_app
from src.service.config import MODE_REAL, MODE_STUB, Settings
from src.service.model_loader import sha256_of_file
from src.service.schemas import CLASS_TO_CODE, SCHEMA_VERSION
from src.transport.mock_source import load_window
from src.transport.publisher import Publisher, PublishOutcome

ROOT = Path(__file__).resolve().parents[1]
E9_VERSION = "1.2.0-E9"
E9_SHA256 = "1f41ecac5157963befdf3d1fe2d3ac532001f2993ec96ce7c07bad698262f320"


def settings(mode, tmp_path, manifest=None):
    return Settings(
        host="127.0.0.1",
        port=8080,
        log_level="WARNING",
        log_format="json",
        predictor_mode=mode,
        artifact_dir=str(ROOT / "artifacts"),
        model_manifest=str(manifest or ROOT / "manifests/model-manifest.json"),
        schema_version=SCHEMA_VERSION,
        symbols_source="",
        allowed_symbols=("TEST",),
        max_window_age_ms=900_000,
        clock_skew_ms=0,
        rd_lag_ms=0,
        require_closed_confirmation=True,
        trust_source_ready=False,
        require_explicit_timestamps=True,
        latency_budget_ms=100_000,
        state_dir=str(tmp_path / "state"),
    )


def request_result(client, window):
    response = client.post("/infer/direction", json=window.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    results = response.json()["results"]
    assert len(results) == 1
    return results[0]


def run_chain(cfg, tmp_path, expected_version, real=False):
    ready = load_window("ready")
    now = [ready.generatedAt]
    app = create_app(cfg, now_fn=lambda: now[0])
    publisher = Publisher(tmp_path / "int05.sqlite")
    with TestClient(app) as client:
        readiness = client.get("/readyz")
        assert readiness.status_code == 200, readiness.text
        assert readiness.json()["mode"] == cfg.predictor_mode
        metadata = client.get("/metadata").json()
        assert metadata["model_version"] == expected_version
        if real:
            assert metadata["is_placeholder_builder"] is False
            assert metadata["feature_schema_version"] == "1.0.1"

        result = request_result(client, ready)
        assert result["status"] == "READY", result
        assert result["model_version"] == expected_version
        assert result["generatedAt"] == now[0]
        if real:
            from src.infer import predict_window
            from src.service.model_loader import load_artifact

            item = ready.items[0]
            artifact = load_artifact(cfg.model_manifest, cfg.artifact_dir,
                                     expected_model_version=E9_VERSION)
            reference = predict_window(
                artifact.estimator, np.asarray(item.features, dtype=float),
                item.windowEndTimestamp, now_ms=now[0],
            )
            assert reference["state"] == "READY"
            assert result["state"] == CLASS_TO_CODE[reference["class"]]
            assert result["confidence"] == pytest.approx(reference["confidence"], abs=1e-6)
            assert result["probabilities"] == pytest.approx(reference["probabilities"], abs=1e-6)

        # Publisher вызывает mock receiver: контракт, время, привязка
        # к окну, вероятности, confidence и ключ проверяются им.
        assert publisher.publish(result, ready) == PublishOutcome.SENT
        assert publisher.count_results() == 1
        repeated = request_result(client, ready)
        for key in ("state", "confidence", "probabilities", "idempotency_key"):
            assert repeated[key] == result[key]
        assert publisher.publish(repeated, ready) == PublishOutcome.SUPPRESSED_DUPLICATE
        restarted = Publisher(tmp_path / "int05.sqlite")
        assert restarted.publish(repeated, ready) == PublishOutcome.SUPPRESSED_DUPLICATE
        assert restarted.count_results() == 1

        # Независимые синтетические сценарии; фиксированное время каждого окна.
        for scenario, expected in (
            ("warmup", "WARMUP"),
            ("stale", "STALE"),
            ("gap", "GAP"),
            ("incomplete", "INCOMPLETE"),
            ("schema_error", "SCHEMA_ERROR"),
        ):
            window = load_window("ready" if scenario == "schema_error" else scenario)
            if scenario == "schema_error":
                window.items[0].features[0] = window.items[0].features[0][:-1]
            now[0] = window.generatedAt
            failure = request_result(client, window)
            assert failure["status"] == expected, (scenario, failure)
            for key in ("state", "confidence", "probabilities"):
                assert failure[key] is None, (scenario, key)
            assert restarted.publish(failure, window) == PublishOutcome.REJECTED_NOT_READY
            assert restarted.count_results() == 1

        metrics = restarted.get_metrics()
        assert metrics.accepted == 1
        assert metrics.duplicates == 2
        assert metrics.skipped == 5


def test_int05_stub(tmp_path):
    run_chain(settings(MODE_STUB, tmp_path), tmp_path, "stub-1")


def test_int05_e9(tmp_path, monkeypatch):
    manifest_path = ROOT / "manifests/model-manifest.json"
    artifact_path = ROOT / "artifacts/model_E9.joblib"
    if not artifact_path.is_file():
        pytest.skip("E9 недоступна: нужен артефакт из разрешённого закрытого канала")
    assert manifest_path.is_file(), "Нет манифеста E9"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_version"] == E9_VERSION
    assert manifest["artifact_file"] == artifact_path.name
    assert manifest["sha256"] == E9_SHA256
    assert sha256_of_file(str(artifact_path)) == E9_SHA256
    monkeypatch.setenv("MODEL_VERSION", E9_VERSION)
    run_chain(settings(MODE_REAL, tmp_path), tmp_path, E9_VERSION, real=True)


def test_int05_missing_model(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    window = load_window("ready")
    cfg = settings(MODE_REAL, tmp_path, manifest=tmp_path / "missing.json")
    app = create_app(cfg, now_fn=lambda: window.generatedAt)
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 503
        failure = request_result(client, window)
    assert failure["status"] == "MODEL_ERROR"
    assert all(failure[key] is None for key in ("state", "confidence", "probabilities"))
    publisher = Publisher(tmp_path / "model-error.sqlite")
    assert publisher.publish(failure, window) == PublishOutcome.REJECTED_NOT_READY
    assert publisher.count_results() == 0
