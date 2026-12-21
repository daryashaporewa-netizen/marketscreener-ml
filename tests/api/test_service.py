
from __future__ import annotations

import pytest

from tests.api.conftest import load_fixture
from src.service.schemas import CLASS_NAMES, Reason, WindowStatus


pytestmark = [pytest.mark.contract, pytest.mark.service]


def _post(client, payload):
    return client.post("/infer/direction", json=payload)


def _post_raw(client, name: str):
    import os
    from tests.api.conftest import FIXTURES_DIR

    with open(os.path.join(FIXTURES_DIR, name), "rb") as fh:
        body = fh.read()
    return client.post("/infer/direction", content=body,
                       headers={"Content-Type": "application/json"})


def test_healthz_ok(stub_client):
    r = stub_client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_readyz_ok_in_stub_mode(stub_client):
    body = stub_client.get("/readyz").json()
    assert body["ready"] is True
    assert body["mode"] == "stub"


def test_metadata_declares_stub(stub_client):
    m = stub_client.get("/metadata").json()
    assert m["mode"] == "stub"
    assert m["model_version"] == "stub-1"
    assert m["timeframe"] == "1m"
    assert m["lookbackSteps"] == 64
    assert m["featureColumns"] == ["rd_value", "open", "high", "low", "close", "volume"]


@pytest.mark.parametrize("name", ["ready_up_a.json", "ready_down_b.json", "ready_flat_c.json"])
def test_ready_windows_produce_prediction(stub_client, name):
    res = _post(stub_client, load_fixture(name)).json()["results"][0]
    assert res["status"] == "READY"
    assert res["state"] in (-1, 0, 1)
    assert 0.0 <= res["confidence"] <= 1.0
    assert set(res["probabilities"]) == set(CLASS_NAMES)
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-6
    from src.service.schemas import CODE_TO_CLASS
    assert abs(res["probabilities"][CODE_TO_CLASS[res["state"]]] - res["confidence"]) < 1e-6
    assert res["model_version"] == "stub-1"
    assert res["reason"].startswith("STUB_")
    assert res["processing_id"]
    assert res["idempotency_key"]


def test_response_has_required_fields(stub_client):
    res = _post(stub_client, load_fixture("ready_up_a.json")).json()["results"][0]
    for field in ("symbol", "timeframe", "windowStartTimestamp", "windowEndTimestamp",
                  "numPoints", "status", "reason", "generatedAt", "schema_version",
                  "model_version", "state", "confidence", "probabilities", "processing_id"):
        assert res[field] is not None, f"нет обязательного поля {field}"


def test_idempotency_key_stable_across_repeats(stub_client):
    payload = load_fixture("ready_up_a.json")
    r1 = _post(stub_client, payload).json()["results"][0]
    r2 = _post(stub_client, payload).json()["results"][0]
    assert r1["idempotency_key"] == r2["idempotency_key"]
    assert r1["processing_id"] != r2["processing_id"]


NEGATIVE_CASES = [
    ("warmup_short_history.json", "WARMUP", Reason.WARMUP_INSUFFICIENT_HISTORY),
    ("stale_old_window.json", "STALE", Reason.STALE_AGE_EXCEEDED),
    ("stale_future_window.json", "STALE", Reason.STALE_FUTURE_TIMESTAMP),
    ("gap_missing_minute.json", "GAP", Reason.GAP_STEP_MISMATCH),
    ("duplicate_point.json", "GAP", Reason.GAP_DUPLICATE),
    ("gap_non_monotonic.json", "GAP", Reason.GAP_NON_MONOTONIC),
    ("bar_unclosed_last.json", "INCOMPLETE", Reason.BAR_NOT_CLOSED),
    ("metadata_missing.json", "INCOMPLETE", Reason.METADATA_MISSING),
    ("schema_bad_shape_65rows.json", "SCHEMA_ERROR", Reason.SCHEMA_BAD_SHAPE),
    ("schema_bad_shape_5cols.json", "SCHEMA_ERROR", Reason.SCHEMA_BAD_SHAPE),
    ("schema_column_order.json", "SCHEMA_ERROR", Reason.SCHEMA_COLUMN_ORDER),
    ("schema_nonfinite_nan.json", "SCHEMA_ERROR", Reason.SCHEMA_NON_FINITE),
    ("schema_nonfinite_inf.json", "SCHEMA_ERROR", Reason.SCHEMA_NON_FINITE),
    ("schema_bad_dtype.json", "SCHEMA_ERROR", Reason.SCHEMA_BAD_DTYPE),
    ("schema_unknown_symbol.json", "SCHEMA_ERROR", Reason.SCHEMA_UNKNOWN_SYMBOL),
    ("schema_bad_timeframe.json", "SCHEMA_ERROR", Reason.SCHEMA_BAD_TIMEFRAME),
    ("schema_bad_lookback.json", "SCHEMA_ERROR", Reason.SCHEMA_BAD_LOOKBACK),
    ("schema_ohlc_inconsistent.json", "SCHEMA_ERROR", Reason.SCHEMA_OHLC_INCONSISTENT),
    ("schema_non_positive_price.json", "SCHEMA_ERROR", Reason.SCHEMA_NON_POSITIVE_PRICE),
    ("schema_negative_volume.json", "SCHEMA_ERROR", Reason.SCHEMA_NEGATIVE_VOLUME),
    ("schema_point_count.json", "SCHEMA_ERROR", Reason.SCHEMA_POINT_COUNT_MISMATCH),
    ("schema_window_bounds.json", "SCHEMA_ERROR", Reason.SCHEMA_WINDOW_BOUNDS),
]


@pytest.mark.parametrize("name,status,reason", NEGATIVE_CASES)
def test_negative_fixture_maps_to_expected_diagnosis(stub_client, name, status, reason):
    res = _post_raw(stub_client, name).json()["results"][0]
    assert res["status"] == status, f"{name}: {res['status']} != {status}"
    assert res["reason"] == reason, f"{name}: {res['reason']} != {reason}"


@pytest.mark.parametrize("name,status,reason", NEGATIVE_CASES)
def test_negative_fixture_carries_no_prediction(stub_client, name, status, reason):
    res = _post_raw(stub_client, name).json()["results"][0]
    assert res["state"] is None
    assert res["confidence"] is None
    assert res["probabilities"] is None


def test_every_non_ready_status_covered(fixtures_index):
    covered = {status for _, status, _ in NEGATIVE_CASES}
    window_statuses = {
        WindowStatus.WARMUP, WindowStatus.STALE, WindowStatus.GAP,
        WindowStatus.INCOMPLETE, WindowStatus.SCHEMA_ERROR,
    }
    expected = {s.value for s in window_statuses}
    missing = expected - covered
    assert not missing, f"не покрыты статусы отказа: {missing}"
    assert "MODEL_ERROR" not in covered


def test_mixed_envelope_per_item_status(stub_client):
    results = _post(stub_client, load_fixture("mixed_envelope.json")).json()["results"]
    assert len(results) == 3
    assert [r["status"] for r in results] == ["READY", "WARMUP", "GAP"]
    assert results[0]["state"] is not None
    assert results[1]["state"] is None
    assert results[2]["state"] is None


def test_empty_items_is_not_a_signal(stub_client):
    res = _post(stub_client, load_fixture("empty_items.json")).json()["results"][0]
    assert res["status"] == "SCHEMA_ERROR"
    assert res["reason"] == Reason.ITEMS_EMPTY
    assert res["state"] is None


def test_malformed_body_422_without_predictions(stub_client):
    r = _post(stub_client, {"timeframe": "1m"})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "MALFORMED_BODY"
    assert body["results"] == []


def test_unknown_field_422(stub_client):
    payload = load_fixture("ready_up_a.json")
    payload["bogus"] = 1
    assert _post(stub_client, payload).status_code == 422


def test_invalid_json_body_422(stub_client):
    r = stub_client.post("/infer/direction", content=b"{not json",
                         headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_metadata_missing_allowed_when_not_required(stub_client):
    from src.service.config import load_settings
    from tests.api.conftest import make_settings, NOW_MS
    from src.service.app import create_app
    from fastapi.testclient import TestClient

    default_settings = make_settings(require_closed=False)
    client = TestClient(create_app(default_settings, now_fn=lambda: NOW_MS))
    res = _post(client, load_fixture("metadata_missing.json")).json()["results"][0]
    assert res["status"] == "READY", f"отсутствие необязательного поля не должно отвергать окно: {res}"
    assert res["state"] in (-1, 0, 1)

    for req in (True, False):
        strict = TestClient(create_app(make_settings(require_closed=req), now_fn=lambda: NOW_MS))
        r = _post(strict, load_fixture("bar_unclosed_last.json")).json()["results"][0]
        assert r["status"] == "INCOMPLETE", f"require_closed={req}: явный not-closed должен отвергаться"
        assert r["reason"] == Reason.BAR_NOT_CLOSED


def test_real_mode_without_artifact_refuses_but_does_not_predict(monkeypatch, tmp_path):
    from src.service.config import MODE_REAL
    from tests.api.conftest import make_settings, NOW_MS
    from src.service.app import create_app
    from fastapi.testclient import TestClient

    settings = make_settings(MODE_REAL)
    broken = tmp_path / "no-artifacts"
    broken.mkdir()
    settings = type(settings)(**{**settings.__dict__, "artifact_dir": str(broken)})

    app = create_app(settings, now_fn=lambda: NOW_MS)
    client = TestClient(app)

    assert client.get("/readyz").status_code == 503
    assert client.get("/readyz").json()["ready"] is False

    res = client.post("/infer/direction", json=load_fixture("ready_up_a.json")).json()["results"][0]
    assert res["status"] == "MODEL_ERROR"
    assert res["reason"] == Reason.MODEL_MISSING
    assert res["state"] is None
    assert res["confidence"] is None
