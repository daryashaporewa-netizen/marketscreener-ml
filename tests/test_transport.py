import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.service.schemas import make_idempotency_key
from src.transport.mock_source import load_window
from src.transport.publisher import Publisher, PublishOutcome


FIXTURES_DIR = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "integration"
)


def load_payload(scenario):
    path = FIXTURES_DIR / f"{scenario}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def publisher(tmp_path):
    return Publisher(tmp_path / "test.db")


# Проверяем первую отправку
def test_first_delivery(publisher):
    window = load_window("ready")
    payload = load_payload("ready")

    assert publisher.publish(payload, window) == PublishOutcome.SENT
    assert publisher.count_results() == 1


# Проверяем повторную отправку
def test_duplicate_delivery(publisher):
    window = load_window("ready")
    payload = load_payload("ready")

    publisher.publish(payload, window)

    assert (
        publisher.publish(payload, window)
        == PublishOutcome.SUPPRESSED_DUPLICATE
    )
    assert publisher.count_results() == 1


# Проверяем сохранение ключа при повторной инициализации
def test_persistent_key(tmp_path):
    db_path = tmp_path / "test.db"
    window = load_window("ready")
    payload = load_payload("ready")

    publisher = Publisher(db_path)
    assert publisher.publish(payload, window) == PublishOutcome.SENT

    new_publisher = Publisher(db_path)

    assert (
        new_publisher.publish(payload, window)
        == PublishOutcome.SUPPRESSED_DUPLICATE
    )
    assert new_publisher.count_results() == 1


# Другая версия модели формирует новый ключ
def test_different_model_version(publisher):
    window = load_window("ready")
    payload = load_payload("ready")

    assert publisher.publish(payload, window) == PublishOutcome.SENT

    payload["model_version"] = "test-2"
    payload["idempotency_key"] = make_idempotency_key(
        payload["symbol"],
        payload["timeframe"],
        payload["windowEndTimestamp"],
        payload["model_version"],
    )

    assert publisher.publish(payload, window) == PublishOutcome.SENT
    assert publisher.count_results() == 2


# Диагностические ответы не публикуются
@pytest.mark.parametrize(
    "payload_scenario, window_scenario",
    [
        ("warmup", "warmup"),
        ("stale", "stale"),
        ("gap", "gap"),
        ("incomplete", "incomplete"),
        ("schema_error", "ready"),
        ("model_error", "ready"),
    ],
)
def test_non_ready_not_published(
    publisher,
    payload_scenario,
    window_scenario,
):
    window = load_window(window_scenario)
    payload = load_payload(payload_scenario)

    assert (
        publisher.publish(payload, window)
        == PublishOutcome.REJECTED_NOT_READY
    )
    assert publisher.count_results() == 0


# Некорректные результаты не сохраняются
@pytest.mark.parametrize(
    "field, value",
    [
        ("idempotency_key", "invalid"),
        ("windowEndTimestamp", 0),
    ],
)
def test_invalid_result(publisher, field, value):
    window = load_window("ready")
    payload = load_payload("ready")
    payload[field] = value

    with pytest.raises(ValueError):
        publisher.publish(payload, window)

    assert publisher.count_results() == 0


# Проверяем содержимое сохранённого результата
def test_saved_payload(publisher):
    window = load_window("ready")
    payload = load_payload("ready")

    publisher.publish(payload, window)

    with closing(sqlite3.connect(publisher.db_path)) as conn:
        row = conn.execute(
            "SELECT payload FROM accepted_results"
        ).fetchone()

    assert json.loads(row[0]) == payload
