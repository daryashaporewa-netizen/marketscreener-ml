
from __future__ import annotations

import copy

import pytest

from src.service import contract_ds
from src.service.contract_ds import EXTERNAL_CONTRACT_VERSION, parse, translate
from src.service.schemas import LOOKBACK_STEPS, MINUTE_MS, Reason, WindowStatus


pytestmark = [pytest.mark.contract]

BASE_TS = 1_769_999_900_000
SYMBOL = "SYNTH-A"


def _rows(n: int = LOOKBACK_STEPS, start: float = 100.0) -> list[list[float]]:
    rows = []
    price = start
    for i in range(n):
        o = price
        c = price + 0.01
        rows.append([0.5 + i, round(o, 6), round(max(o, c) + 0.02, 6),
                     round(min(o, c) - 0.02, 6), round(c, 6), 1000.0 + i])
        price = c
    return rows


def ds_envelope(**item_over) -> dict:
    n = item_over.pop("pointsCollected", LOOKBACK_STEPS)
    item = {
        "symbol": SYMBOL,
        "state": "READY",
        "reason": None,
        "pointsCollected": n,
        "expectedPoints": item_over.pop("expectedPoints", n),
        "windowStartTimestamp": BASE_TS,
        "windowEndTimestamp": BASE_TS + (n - 1) * MINUTE_MS,
        "features": _rows(n),
    }
    item.update(item_over)
    return {
        "contractVersion": EXTERNAL_CONTRACT_VERSION,
        "timeframe": "1m",
        "lookbackSteps": LOOKBACK_STEPS,
        "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
        "generatedAt": BASE_TS + n * MINUTE_MS + 1_000,
        "items": [item],
    }


def _parse_env(raw: dict):
    ext = parse(raw)
    assert ext is not None, "внешний конверт обязан разбираться"
    return ext


@pytest.mark.unit
def test_contract_version_required_and_checked():
    raw = ds_envelope()
    raw["contractVersion"] = "model-window-64x6-v999"
    res = translate(_parse_env(raw))
    assert res.envelope_ok is False
    assert res.envelope_status is WindowStatus.SCHEMA_ERROR


@pytest.mark.unit
def test_unknown_extra_fields_are_tolerated():
    raw = ds_envelope()
    raw["someFutureField"] = {"a": 1}
    raw["items"][0]["someFutureItemField"] = 7
    res = translate(_parse_env(raw))
    assert res.envelope_ok is True
    assert res.items[0].item is not None


@pytest.mark.unit
def test_column_order_mismatch_rejects_whole_envelope():
    raw = ds_envelope()
    raw["featureColumns"] = ["open", "rd_value", "high", "low", "close", "volume"]
    res = translate(_parse_env(raw))
    assert res.envelope_ok is False
    assert res.envelope_reason == Reason.SCHEMA_COLUMN_ORDER


@pytest.mark.unit
def test_empty_items():
    raw = ds_envelope()
    raw["items"] = []
    res = translate(_parse_env(raw))
    assert res.envelope_ok is False
    assert res.envelope_reason == Reason.ITEMS_EMPTY


@pytest.mark.parametrize("src_reason,our_status,our_reason", [
    ("not_enough_points", WindowStatus.WARMUP, Reason.WARMUP_INSUFFICIENT_HISTORY),
    ("gap_detected", WindowStatus.GAP, Reason.GAP_STEP_MISMATCH),
    ("stale_data", WindowStatus.STALE, Reason.STALE_AGE_EXCEEDED),
    ("missing_joined_rows", WindowStatus.INCOMPLETE, Reason.METADATA_MISSING),
])
@pytest.mark.unit
def test_source_warmup_maps_to_our_status(src_reason, our_status, our_reason):
    res = translate(_parse_env(ds_envelope(state="WARMUP", reason=src_reason)))
    t = res.items[0]
    assert t.item is None, "неготовое окно не должно доходить до валидации/модели"
    assert t.source_status is our_status
    assert t.source_reason == our_reason
    assert t.details["source_reason"] == src_reason


@pytest.mark.unit
def test_unknown_source_state_is_not_guessed():
    res = translate(_parse_env(ds_envelope(state="SOMETHING_ELSE")))
    t = res.items[0]
    assert t.item is None
    assert t.source_status is WindowStatus.SCHEMA_ERROR
    assert "неизвестное" in t.details["why"]


@pytest.mark.unit
def test_points_collected_less_than_expected_is_warmup():
    res = translate(_parse_env(ds_envelope(pointsCollected=40, expectedPoints=64)))
    t = res.items[0]
    assert t.item is None
    assert t.source_status is WindowStatus.WARMUP
    assert t.details["pointsCollected"] == 40


@pytest.mark.unit
def test_missing_point_counts_is_schema_error():
    raw = ds_envelope()
    del raw["items"][0]["pointsCollected"]
    res = translate(_parse_env(raw))
    assert res.items[0].source_status is WindowStatus.SCHEMA_ERROR


@pytest.mark.unit
def test_timestamps_derived_for_ready_window():
    res = translate(_parse_env(ds_envelope()))
    item = res.items[0].item
    assert item.timestamps is not None
    assert len(item.timestamps) == LOOKBACK_STEPS
    assert item.timestamps[0] == BASE_TS
    assert item.timestamps[5] == BASE_TS + 5 * MINUTE_MS
    assert item.timestamps[-1] == item.windowEndTimestamp


@pytest.mark.unit
def test_timestamps_not_derived_for_warmup():
    res = translate(_parse_env(ds_envelope(state="WARMUP", reason="gap_detected")))
    assert res.items[0].item is None


@pytest.mark.unit
def test_trust_source_ready_true_confirms_closure():
    res = translate(_parse_env(ds_envelope()), trust_source_ready=True)
    assert res.items[0].item.lastBarClosed is True


@pytest.mark.unit
def test_trust_source_ready_false_keeps_metadata_absent():
    res = translate(_parse_env(ds_envelope()), trust_source_ready=False)
    assert res.items[0].item.lastBarClosed is None


@pytest.mark.service
def test_ds_endpoint_accepts_string_state(stub_client):
    raw = ds_envelope(state="WARMUP", reason="not_enough_points")
    r = stub_client.post("/ds/infer", json=raw)
    assert r.status_code == 200, "неготовное окно источника — это 200 с диагнозом, не 422"
    res = r.json()["results"][0]
    assert res["status"] == "WARMUP"
    assert res["reason"] == Reason.WARMUP_INSUFFICIENT_HISTORY
    assert res["state"] is None


@pytest.mark.service
def test_ds_endpoint_ready_path(stub_client):
    res = stub_client.post("/ds/infer", json=ds_envelope()).json()["results"][0]
    assert res["status"] == "READY"
    assert res["state"] in (-1, 0, 1)
    assert res["model_version"] == "stub-1"
    assert res["idempotency_key"]


@pytest.mark.service
def test_ds_endpoint_validates_like_internal_path(stub_client):
    import json as _json
    raw = ds_envelope()
    raw["items"][0]["features"][10][2] = float("nan")
    r = stub_client.post("/ds/infer", content=_json.dumps(raw).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
    res = r.json()["results"][0]
    assert res["status"] == "SCHEMA_ERROR"
    assert res["reason"] == Reason.SCHEMA_NON_FINITE
    assert res["state"] is None


@pytest.mark.service
def test_ds_endpoint_gap_inside_features_caught_by_us(stub_client):
    raw = ds_envelope()
    item = raw["items"][0]
    item["features"] = item["features"][:-1]
    res = stub_client.post("/ds/infer", json=raw).json()["results"][0]
    assert res["status"] in ("WARMUP", "SCHEMA_ERROR")
    assert res["state"] is None


@pytest.mark.service
def test_ds_endpoint_malformed_body_422(stub_client):
    r = stub_client.post("/ds/infer", content=b"{not json",
                         headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["results"] == []


@pytest.mark.service
def test_internal_endpoint_untouched_by_external_contract(stub_client):
    from tests.api.conftest import load_fixture
    res = stub_client.post("/infer/direction", json=load_fixture("ready_up_a.json")).json()["results"][0]
    assert res["status"] == "READY"
    assert res["schema_version"] == "internal-1m/1"


@pytest.mark.service
def test_ds_and_internal_do_not_share_state_semantics(stub_client):
    internal = stub_client.post("/infer/direction", json={
        "schema_version": "internal-1m/1", "timeframe": "1m", "lookbackSteps": 64,
        "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
        "generatedAt": BASE_TS + 64 * MINUTE_MS + 1_000,
        "items": [{"symbol": SYMBOL, "numPoints": 64,
                   "windowStartTimestamp": BASE_TS,
                   "windowEndTimestamp": BASE_TS + 63 * MINUTE_MS,
                   "features": _rows(), "timestamps": [BASE_TS + i * MINUTE_MS for i in range(64)],
                   "lastBarClosed": True, "lastBarComplete": True}],
    }).json()["results"][0]
    ds = stub_client.post("/ds/infer", json=ds_envelope()).json()["results"][0]

    for r in (internal, ds):
        assert r["state"] is None or isinstance(r["state"], int)
    assert internal["status"] == "READY" and ds["status"] == "READY"
