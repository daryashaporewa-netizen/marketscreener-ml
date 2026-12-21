from __future__ import annotations

import pytest

from src.service.config import load_settings
from src.service.schemas import MINUTE_MS
from tests.api.conftest import make_settings


pytestmark = [pytest.mark.contract]

ABSENT = "MISIAPI_ABSENT_PREFIX_"


def _defaults():
    return load_settings(ABSENT)


@pytest.mark.unit
def test_trust_source_ready_defaults_false():
    assert _defaults().trust_source_ready is False


@pytest.mark.unit
def test_require_closed_confirmation_defaults_false():
    assert _defaults().require_closed_confirmation is False


@pytest.mark.service
def test_default_pair_does_not_reject_external_ready_window():
    now = 2_000_000_000_000
    wend = now - 61_000
    settings = make_settings(require_closed=False, trust_source_ready=False)
    from src.service.app import create_app
    from fastapi.testclient import TestClient
    client = TestClient(create_app(settings, now_fn=lambda: now))

    n = 64
    ts = [wend - (n - 1 - i) * MINUTE_MS for i in range(n)]
    rows = []
    for i in range(n):
        p = 100.0 + i * 0.1
        rows.append([0.5, round(p, 2), round(p + 0.2, 2),
                     round(p - 0.2, 2), round(p + 0.1, 2), 100.0 + i])
    envelope = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": n,
        "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
        "generatedAt": wend + MINUTE_MS + 1_000,
        "items": [{
            "symbol": "SYNTH-A", "state": "READY", "reason": None,
            "pointsCollected": n, "expectedPoints": n,
            "windowStartTimestamp": ts[0], "windowEndTimestamp": ts[-1],
            "features": rows,
        }],
    }

    res = client.post("/ds/infer", json=envelope).json()["results"][0]
    assert res["status"] == "READY", "пара дефолтов не должна отбраковать годное окно"
    assert res["reason"] != "METADATA_MISSING"


@pytest.mark.unit
def test_closure_not_inferred_from_source_ready_alone():
    from src.service.contract_ds import translate, parse
    now = 2_000_000_000_000
    wend = now - 61_000
    n = 64
    ts = [wend - (n - 1 - i) * MINUTE_MS for i in range(n)]
    rows = [[0.5, 100.0, 100.2, 99.8, 100.1, 100.0] for _ in range(n)]
    envelope = {
        "contractVersion": "model-window-64x6-v1",
        "timeframe": "1m",
        "lookbackSteps": n,
        "featureColumns": ["rd_value", "open", "high", "low", "close", "volume"],
        "generatedAt": wend + MINUTE_MS + 1_000,
        "items": [{
            "symbol": "SYNTH-A", "state": "READY", "reason": None,
            "pointsCollected": n, "expectedPoints": n,
            "windowStartTimestamp": ts[0], "windowEndTimestamp": ts[-1],
            "features": rows,
        }],
    }
    item = translate(parse(envelope), trust_source_ready=False).items[0]
    assert item.item.lastBarClosed is None, "READY источника не подтверждает закрытость"
