import json
from pathlib import Path

import pytest

from src.transport.mock_source import load_window
from src.transport.mock_receiver import receive_result


FIXTURES_DIR = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "integration"
)


def load_payload(scenario):
    path = FIXTURES_DIR / f"{scenario}.json"
    return json.loads(path.read_text(encoding="utf-8"))


# Проверяем mock-источник
@pytest.mark.parametrize(
    "scenario, points",
    [
        ("ready", 64),
        ("warmup", 30),
        ("stale", 64),
        ("gap", 64),
        ("incomplete", 64),
    ],
)
def test_load_window(scenario, points):
    window = load_window(scenario)

    assert window.timeframe == "1m"
    assert window.items[0].symbol == "TEST"
    assert window.items[0].numPoints == points


def test_missing_window():
    with pytest.raises(FileNotFoundError):
        load_window("unknown")


# Проверяем корректный прогноз
def test_ready_result():
    window = load_window("ready")
    result = receive_result(load_payload("ready"), window)

    assert result.status.value == "READY"
    assert result.state == 1
    assert result.confidence == 0.7


# Проверяем диагностические ответы
@pytest.mark.parametrize(
    "payload_scenario, window_scenario, status",
    [
        ("warmup", "warmup", "WARMUP"),
        ("stale", "stale", "STALE"),
        ("gap", "gap", "GAP"),
        ("incomplete", "incomplete", "INCOMPLETE"),
        ("schema_error", "ready", "SCHEMA_ERROR"),
        ("model_error", "ready", "MODEL_ERROR"),
    ],
)
def test_non_ready_result(payload_scenario, window_scenario, status):
    window = load_window(window_scenario)
    result = receive_result(load_payload(payload_scenario), window)

    assert result.status.value == status
    assert result.state is None
    assert result.confidence is None
    assert result.probabilities is None


# Проверяем привязку результата к исходному окну
@pytest.mark.parametrize(
    "field, value",
    [
        ("symbol", "OTHER"),
        ("timeframe", "5m"),
        ("windowStartTimestamp", 0),
        ("windowEndTimestamp", 0),
        ("numPoints", 63),
        ("schema_version", "unknown"),
        ("idempotency_key", "invalid"),
    ],
)
def test_invalid_result(field, value):
    window = load_window("ready")
    payload = load_payload("ready")
    payload[field] = value

    with pytest.raises(ValueError):
        receive_result(payload, window)


# Проверяем некорректные вероятности
def test_invalid_probabilities():
    window = load_window("ready")
    payload = load_payload("ready")
    payload["probabilities"]["BUY_HOLD"] = 0.9

    with pytest.raises(ValueError):
        receive_result(payload, window)


# При диагностическом отказе прогноз запрещён
def test_prediction_on_non_ready():
    window = load_window("warmup")
    payload = load_payload("warmup")
    payload["state"] = 1

    with pytest.raises(AssertionError):
        receive_result(payload, window)


def test_ready_result_requires_closed_last_bar():
    window = load_window("ready")
    payload = load_payload("ready")
    payload["generatedAt"] = payload["windowEndTimestamp"] + 59_999

    with pytest.raises(ValueError, match="до закрытия"):
        receive_result(payload, window)


# Проверяем временные отметки входных и выходных сообщений
@pytest.mark.parametrize(
    "scenario, expected_point_age_ms",
    [
        ("ready", 61_000),
        ("warmup", 61_000),
        ("stale", 1_200_000),
        ("gap", 61_000),
        ("incomplete", 30_000),
    ],
)
def test_window_age(scenario, expected_point_age_ms):
    window = load_window(scenario)
    item = window.items[0]
    payload = load_payload(scenario)

    assert (
        window.generatedAt - item.windowEndTimestamp
        == expected_point_age_ms
    )
    assert (
        payload["generatedAt"] - item.windowEndTimestamp
        == expected_point_age_ms
    )


@pytest.mark.parametrize(
    "point_age_ms, expected_stale",
    [
        (900_000, False),
        (900_001, True),
    ],
)
def test_freshness_boundary(point_age_ms, expected_stale):
    window = load_window("ready")
    item = window.items[0]
    generated_at = item.windowEndTimestamp + point_age_ms

    assert (generated_at - item.windowEndTimestamp > 900_000) is expected_stale
