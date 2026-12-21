from __future__ import annotations

import json
import logging
import os

import numpy as np
import pytest

from src.service.schemas import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    LOOKBACK_STEPS,
    MINUTE_MS,
    Reason,
    WindowStatus,
)
from tests.api.conftest import FIXTURES_DIR, NOW_MS, load_fixture

pytestmark = [pytest.mark.service, pytest.mark.contract]

NON_READY_FIXTURES = [
    "warmup_short_history.json",
    "stale_old_window.json",
    "stale_future_window.json",
    "gap_missing_minute.json",
    "duplicate_point.json",
    "gap_non_monotonic.json",
    "bar_unclosed_last.json",
    "metadata_missing.json",
    "schema_bad_shape_65rows.json",
    "schema_bad_shape_5cols.json",
    "schema_column_order.json",
    "schema_nonfinite_nan.json",
    "schema_nonfinite_inf.json",
    "schema_bad_dtype.json",
    "schema_unknown_symbol.json",
    "schema_bad_timeframe.json",
    "schema_bad_lookback.json",
    "schema_ohlc_inconsistent.json",
    "schema_non_positive_price.json",
    "schema_negative_volume.json",
    "schema_point_count.json",
    "schema_window_bounds.json",
]


class _CountingPredictor:
    """Обёртка предиктора со счётчиком вызовов (инвариант no-signal)."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def predict(self, window, *, window_end_ms=None):
        self.calls += 1
        return self._inner.predict(window, window_end_ms=window_end_ms)


class _RaisingPredictor:
    model_version = "raising-1"
    schema_version = "internal-1m/1"
    feature_schema_version = "fs-1"
    is_placeholder = False

    def predict(self, window, *, window_end_ms=None):
        raise RuntimeError("синтетический сбой предсказания")


def _install_counter(client):
    counter = _CountingPredictor(client.app.state.api.predictor)
    client.app.state.api.predictor = counter
    return counter


def _post(client, payload):
    return client.post("/infer/direction", json=payload).json()["results"][0]


def _post_raw(client, name):
    with open(os.path.join(FIXTURES_DIR, name), "rb") as fh:
        body = fh.read()
    return client.post("/infer/direction", content=body,
                       headers={"Content-Type": "application/json"}).json()["results"][0]


# ── A. Границы допустимого ────────────────────────────────────────────────

def test_zero_volume_is_allowed(stub_client):
    payload = load_fixture("ready_up_a.json")
    payload["items"][0]["features"] = [
        [row[0], row[1], row[2], row[3], row[4], 0.0] for row in payload["items"][0]["features"]
    ]
    res = _post(stub_client, payload)
    assert res["status"] == "READY", res


def test_negative_volume_is_rejected(stub_client):
    payload = load_fixture("ready_up_a.json")
    features = payload["items"][0]["features"]
    features[0][FEATURE_COLUMNS.index("volume")] = -1.0
    res = _post(stub_client, payload)
    assert res["status"] == "SCHEMA_ERROR"
    assert res["reason"] == Reason.SCHEMA_NEGATIVE_VOLUME
    assert res["state"] is None


def test_num_points_exactly_lookback_passes(stub_client):
    payload = load_fixture("ready_up_a.json")
    item = payload["items"][0]
    assert item["numPoints"] == LOOKBACK_STEPS == 64
    res = _post(stub_client, payload)
    assert res["status"] == "READY"
    assert res["numPoints"] == LOOKBACK_STEPS


# ── B. MODEL_ERROR в матриксе отказов ─────────────────────────────────────

def test_model_error_not_ready_carries_no_prediction(stub_client):
    counter = _install_counter(stub_client)
    stub_client.app.state.api.ready = False
    stub_client.app.state.api.readiness_reason = Reason.MODEL_MISSING
    res = _post(stub_client, load_fixture("ready_up_a.json"))
    assert res["status"] == "MODEL_ERROR"
    assert res["reason"] == Reason.MODEL_MISSING
    assert res["state"] is None
    assert res["confidence"] is None
    assert res["probabilities"] is None
    assert counter.calls == 0, "предиктор не должен вызываться при not-ready"


def test_model_error_predict_failed_carries_no_prediction(stub_client):
    stub_client.app.state.api.predictor = _RaisingPredictor()
    res = _post(stub_client, load_fixture("ready_up_a.json"))
    assert res["status"] == "MODEL_ERROR"
    assert res["reason"] == Reason.MODEL_PREDICT_FAILED
    assert res["state"] is None
    assert res["confidence"] is None
    assert res["probabilities"] is None


# ── C. Инварианты и свойства ──────────────────────────────────────────────

@pytest.mark.parametrize("name", NON_READY_FIXTURES)
def test_no_signal_invariant_across_all_non_ready_statuses(stub_client, name):
    counter = _install_counter(stub_client)
    res = _post_raw(stub_client, name)
    assert res["status"] != "READY", f"{name}: ожидался отказ, получен READY"
    assert res["state"] is None, f"{name}: state обязан быть None при отказе"
    assert res["confidence"] is None, f"{name}: confidence обязан быть None"
    assert res["probabilities"] is None, f"{name}: probabilities обязаны быть None"
    assert counter.calls == 0, f"{name}: предиктор вызван при отказе валидации ({res['status']})"


def test_every_window_status_has_a_negative_case(stub_client):
    covered = set()
    for name in NON_READY_FIXTURES:
        covered.add(_post_raw(stub_client, name)["status"])
    expected = {
        WindowStatus.WARMUP.value, WindowStatus.STALE.value, WindowStatus.GAP.value,
        WindowStatus.INCOMPLETE.value, WindowStatus.SCHEMA_ERROR.value,
    }
    missing = expected - covered
    assert not missing, f"статусы отказа без покрытия: {missing}"


def test_causality_neighbour_items_do_not_change_prediction(stub_client):
    single = _post(stub_client, load_fixture("ready_up_a.json"))
    payload = load_fixture("ready_up_a.json")
    payload["items"].append(load_fixture("ready_down_b.json")["items"][0])
    payload["generatedAt"] = NOW_MS
    multi = _post(stub_client, payload)
    assert multi["symbol"] == single["symbol"]
    assert multi["status"] == single["status"]
    assert multi["state"] == single["state"]
    assert multi["confidence"] == single["confidence"]
    assert multi["probabilities"] == single["probabilities"]


def test_reproducibility_two_runs_identical(stub_client):
    payload = load_fixture("ready_up_a.json")
    first = _post(stub_client, payload)
    second = _post(stub_client, payload)
    volatile = {"processing_id", "generatedAt"}
    a = {k: v for k, v in first.items() if k not in volatile}
    b = {k: v for k, v in second.items() if k not in volatile}
    assert a == b, "повторный прогон дал различающийся результат"
    assert first["idempotency_key"] == second["idempotency_key"]


def test_log_record_has_required_fields_and_no_features(stub_client, monkeypatch):
    from src.service import app as app_module

    emitted = []
    monkeypatch.setattr(
        app_module, "log_event",
        lambda logger, level, message, **fields: emitted.append((level, message, fields)),
    )
    _post(stub_client, load_fixture("ready_up_a.json"))

    results = [e for e in emitted if e[1] == "inference result"]
    assert results, "успешный путь обязан оставить запись журнала"
    required = {"processing_id", "symbol", "timeframe", "window_end", "status",
                "reason", "model_version", "schema_version", "latency_ms", "mode"}
    for level, message, fields in results:
        assert required <= set(fields), f"нет обязательных полей: {required - set(fields)}"
        assert "features" not in fields, "массив признаков в журнале запрещён"
        blob = json.dumps(fields, ensure_ascii=False, default=str)
        first_close = load_fixture("ready_up_a.json")["items"][0]["features"][0][1]
        assert str(first_close) not in blob, \
            "значение признака просочилось в журнал"


def test_log_never_contains_raw_window_arrays(stub_client, monkeypatch):
    from src.service import app as app_module

    emitted = []
    monkeypatch.setattr(
        app_module, "log_event",
        lambda logger, level, message, **fields: emitted.append((level, message, fields)),
    )
    _post(stub_client, load_fixture("ready_up_a.json"))
    for level, message, fields in emitted:
        for key, value in fields.items():
            assert not isinstance(value, (list, np.ndarray)) or key == "details", \
                f"поле {key} содержит массив — вероятные признаки/сырые данные"


# ── D. Транспорт и форма тела ─────────────────────────────────────────────

def test_oversized_envelope_is_rejected_or_bounded(stub_client):
    payload = load_fixture("ready_up_a.json")
    big = dict(payload)
    big["items"] = [dict(payload["items"][0]) for _ in range(500)]
    resp = stub_client.post("/infer/direction", json=big)
    assert resp.status_code in (200, 413, 422), resp.status_code


def test_empty_items_is_schema_error_no_signal(stub_client):
    counter = _install_counter(stub_client)
    payload = load_fixture("ready_up_a.json")
    payload["items"] = []
    resp = stub_client.post("/infer/direction", json=payload).json()
    res = resp["results"][0]
    assert res["status"] == "SCHEMA_ERROR"
    assert res["reason"] == Reason.ITEMS_EMPTY
    assert res["state"] is None
    assert counter.calls == 0
