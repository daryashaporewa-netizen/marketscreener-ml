import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.service.schemas import make_idempotency_key
from src.transport.mock_source import load_window
from src.transport.mock_receiver import receive_result
from src.transport.publisher import (
    PermanentDeliveryError,
    Publisher,
    PublishOutcome,
    RetryPolicy,
    TransientDeliveryError,
)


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


def test_reconnect_after_transient_error_with_bounded_backoff(tmp_path):
    calls = 0
    delays = []
    now = [0.0]

    def clock():
        return now[0]

    def sleep(delay):
        delays.append(delay)
        now[0] += delay

    def flaky_receiver(payload, window):
        nonlocal calls
        calls += 1
        now[0] += 0.2
        if calls < 3:
            raise TransientDeliveryError("temporary connection failure")
        return receive_result(payload, window)

    publisher = Publisher(
        tmp_path / "test.db",
        receiver=flaky_receiver,
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_backoff_seconds=0.25,
            backoff_multiplier=4,
            max_backoff_seconds=0.5,
        ),
        sleep=sleep,
        clock=clock,
    )

    assert (
        publisher.publish(load_payload("ready"), load_window("ready"))
        == PublishOutcome.SENT
    )
    assert calls == 3
    assert delays == [0.25, 0.5]
    metrics = publisher.get_metrics()
    assert metrics.attempted == 1
    assert metrics.accepted == 1
    assert metrics.retries == 2
    assert metrics.transient_failures == 2
    assert metrics.delivery_latency_seconds_total == pytest.approx(1.35)
    assert now[0] == pytest.approx(1.35)


def test_transient_error_stops_after_max_attempts(tmp_path):
    calls = 0
    delays = []

    def unavailable_receiver(payload, window):
        nonlocal calls
        calls += 1
        raise TransientDeliveryError("service unavailable")

    publisher = Publisher(
        tmp_path / "test.db",
        receiver=unavailable_receiver,
        retry_policy=RetryPolicy(max_attempts=2),
        sleep=delays.append,
    )

    with pytest.raises(TransientDeliveryError):
        publisher.publish(load_payload("ready"), load_window("ready"))

    assert calls == 2
    assert len(delays) == 1
    assert publisher.count_results() == 0
    assert publisher.get_metrics().transient_failures == 2


def test_permanent_error_is_not_retried(tmp_path):
    calls = 0
    delays = []

    def rejected_receiver(payload, window):
        nonlocal calls
        calls += 1
        raise PermanentDeliveryError("invalid contract")

    publisher = Publisher(
        tmp_path / "test.db",
        receiver=rejected_receiver,
        retry_policy=RetryPolicy(max_attempts=5),
        sleep=delays.append,
    )

    with pytest.raises(PermanentDeliveryError):
        publisher.publish(load_payload("ready"), load_window("ready"))

    assert calls == 1
    assert delays == []
    assert publisher.get_metrics().permanent_failures == 1


def test_metrics_and_idempotency_survive_restart(tmp_path):
    db_path = tmp_path / "test.db"
    window = load_window("ready")
    payload = load_payload("ready")

    first_publisher = Publisher(db_path)
    assert first_publisher.publish(payload, window) == PublishOutcome.SENT

    restarted_publisher = Publisher(db_path)
    assert (
        restarted_publisher.publish(payload, window)
        == PublishOutcome.SUPPRESSED_DUPLICATE
    )

    metrics = restarted_publisher.get_metrics()
    assert restarted_publisher.count_results() == 1
    assert metrics.attempted == 2
    assert metrics.accepted == 1
    assert metrics.duplicates == 1


def test_result_and_accepted_metric_are_atomic(tmp_path):
    publisher = Publisher(tmp_path / "test.db")

    with closing(sqlite3.connect(publisher.db_path)) as conn:
        with conn:
            conn.execute("""
                CREATE TRIGGER reject_accepted_metric
                BEFORE UPDATE OF value ON delivery_metrics
                WHEN OLD.name = 'accepted'
                BEGIN
                    SELECT RAISE(ABORT, 'metric update failed');
                END
            """)

    with pytest.raises(sqlite3.IntegrityError, match="metric update failed"):
        publisher.publish(load_payload("ready"), load_window("ready"))

    assert publisher.count_results() == 0
    assert publisher.get_metrics().accepted == 0


def test_structured_logs_do_not_include_payload_or_error_message(
    tmp_path,
    caplog,
):
    secret = "secret-token-that-must-not-be-logged"

    def rejected_receiver(payload, window):
        raise PermanentDeliveryError(secret)

    publisher = Publisher(
        tmp_path / "test.db",
        receiver=rejected_receiver,
    )

    with caplog.at_level(logging.INFO):
        with pytest.raises(PermanentDeliveryError):
            publisher.publish(
                {"authorization": secret},
                load_window("ready"),
            )

    assert len(caplog.records) == 1
    event = json.loads(caplog.records[0].message)
    assert event == {
        "attempt": 1,
        "component": "publisher",
        "error_type": "PermanentDeliveryError",
        "event": "delivery_permanent_failure",
    }
    assert secret not in caplog.text
