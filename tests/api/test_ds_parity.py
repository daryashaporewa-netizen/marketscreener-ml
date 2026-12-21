from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from src.service.app import create_app
from src.service.config import MODE_REAL, MODE_STUB
from src.service.schemas import MINUTE_MS, LOOKBACK_STEPS
from tests.api.conftest import make_settings


pytestmark = [pytest.mark.contract, pytest.mark.service]

SYMBOL = "SYNTH-A"
COLS = ["rd_value", "open", "high", "low", "close", "volume"]
SECRET = "секретный-путь-из-текста-исключения"


def _rows(n):
    out = []
    for i in range(n):
        p = 100.0 + i * 0.1
        out.append([0.5, round(p, 2), round(p + 0.2, 2),
                    round(p - 0.2, 2), round(p + 0.1, 2), 100.0 + i])
    return out


def _pairs(wend, generated_at, closed=True):
    n = LOOKBACK_STEPS
    ts = [wend - (n - 1 - i) * MINUTE_MS for i in range(n)]
    feats = _rows(n)
    internal = {
        "schema_version": "internal-1m/1",
        "timeframe": "1m",
        "lookbackSteps": n,
        "featureColumns": COLS,
        "generatedAt": generated_at,
        "items": [{
            "symbol": SYMBOL, "numPoints": n,
            "windowStartTimestamp": ts[0], "windowEndTimestamp": ts[-1],
            "features": feats, "timestamps": ts,
            "lastBarClosed": closed, "lastBarComplete": closed,
        }],
    }
    external = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": n,
        "featureColumns": COLS,
        "generatedAt": generated_at,
        "items": [{
            "symbol": SYMBOL, "state": "READY", "reason": None,
            "pointsCollected": n, "expectedPoints": n,
            "windowStartTimestamp": ts[0], "windowEndTimestamp": ts[-1],
            "features": feats,
        }],
    }
    return internal, external


def _client(now_ms, **kw):
    settings = make_settings(MODE_STUB, **kw)
    return TestClient(create_app(settings, now_fn=lambda: now_ms))


def _post(client, path, payload):
    return client.post(path, json=payload).json()["results"][0]


@pytest.mark.parametrize("wend_age", [61_000, 60_000, 900_000, 900_001, 1_200_000])
def test_endpoints_agree_on_window_freshness(wend_age):
    now = 2_000_000_000_000
    wend = now - wend_age
    i_env, e_env = _pairs(wend, wend + MINUTE_MS + 1_000)
    client = _client(now)
    a = _post(client, "/infer/direction", i_env)
    b = _post(client, "/ds/infer", e_env)
    assert a["status"] == b["status"], (a, b)
    assert a["reason"] == b["reason"], (a, b)


@pytest.mark.parametrize("gen_off", [-1_200_000, -900_001, 0, 1_000])
def test_endpoints_agree_on_envelope_age(gen_off):
    now = 2_000_000_000_000
    wend = now - 61_000
    i_env, e_env = _pairs(wend, wend + MINUTE_MS + gen_off)
    client = _client(now)
    a = _post(client, "/infer/direction", i_env)
    b = _post(client, "/ds/infer", e_env)
    assert a["status"] == b["status"], (gen_off, a, b)
    assert a["reason"] == b["reason"], (gen_off, a, b)


def test_ds_stale_envelope_is_no_longer_predicted():
    now = 2_000_000_000_000
    wend = now - 61_000
    _, e_env = _pairs(wend, wend + MINUTE_MS - 900_001)
    b = _post(_client(now), "/ds/infer", e_env)
    assert b["status"] == "STALE"
    assert b["reason"] == "STALE_ENVELOPE_GENERATED_AT"
    assert b["state"] is None


def test_ds_future_envelope_is_no_longer_predicted():
    now = 2_000_000_000_000
    wend = now - 61_000
    _, e_env = _pairs(wend, now + 120_000)
    b = _post(_client(now), "/ds/infer", e_env)
    assert b["status"] == "STALE"
    assert b["reason"] == "STALE_FUTURE_TIMESTAMP"
    assert b["state"] is None


def test_ds_envelope_without_generated_at_is_not_rejected():
    now = 2_000_000_000_000
    wend = now - 61_000
    _, e_env = _pairs(wend, wend + MINUTE_MS + 1_000)
    e_env.pop("generatedAt")
    b = _post(_client(now), "/ds/infer", e_env)
    assert b["status"] == "READY", "отсутствие необязательного поля не отвергает окно"


@pytest.mark.parametrize("delta, expected", [
    (55_000, "STALE"),
    (59_999, "STALE"),
    (60_000, "READY"),
    (61_000, "READY"),
])
def test_ready_requires_full_minute_close_with_zero_skew(delta, expected):
    now = 2_000_000_000_000
    wend = now - delta
    i_env, e_env = _pairs(wend, wend + MINUTE_MS)
    client = _client(now, require_closed=False)
    assert _post(client, "/infer/direction", i_env)["status"] == expected
    assert _post(client, "/ds/infer", e_env)["status"] == expected


def test_skew_restores_tolerance_when_clocks_differ():
    now = 2_000_000_000_000
    wend = now - 55_000
    i_env, _ = _pairs(wend, wend + MINUTE_MS)
    client = _client(now, clock_skew_ms=5_000, require_closed=False)
    assert _post(client, "/infer/direction", i_env)["status"] == "READY"


class _RaisingPredictor:
    model_version = "broken-1"
    schema_version = "internal-1m/1"
    is_placeholder = False
    feature_schema_version = "fs-1"

    def predict(self, window, *, window_end_ms=None):
        raise ValueError(f"неудача: {SECRET}")


def test_exception_text_never_reaches_response():
    now = 2_000_000_000_000
    wend = now - 61_000
    i_env, e_env = _pairs(wend, wend + MINUTE_MS + 1_000)
    client = _client(now)
    client.app.state.api.predictor = _RaisingPredictor()

    for path in ("/infer/direction", "/ds/infer"):
        resp = client.post(path, json=i_env if path == "/infer/direction" else e_env)
        assert resp.status_code == 200
        body = resp.text
        assert SECRET not in body, f"{path}: текст исключения утёк в ответ"
        result = resp.json()["results"][0]
        assert result["status"] == "MODEL_ERROR"
        assert result["reason"] == "MODEL_PREDICT_FAILED"
        assert result["state"] is None
        assert "error" not in (result.get("details") or {})


def test_exception_text_never_reaches_logs(monkeypatch):
    from src.service import app as app_module

    emitted = []
    monkeypatch.setattr(app_module, "log_event",
                        lambda logger, level, message, **fields: emitted.append((level, message, fields)))

    now = 2_000_000_000_000
    wend = now - 61_000
    i_env, _ = _pairs(wend, wend + MINUTE_MS + 1_000)
    client = _client(now)
    client.app.state.api.predictor = _RaisingPredictor()
    client.post("/infer/direction", json=i_env)

    failures = [e for e in emitted if "failed" in e[1] or e[0] >= 50]
    assert failures, "ошибка прогноза обязана оставить след в журнале"
    for level, message, fields in failures:
        blob = json.dumps({"message": message, "fields": fields}, ensure_ascii=False)
        assert SECRET not in blob
        assert "detail" not in fields
        assert fields.get("error") == "ValueError"
