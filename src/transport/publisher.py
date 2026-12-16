import json
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from src.service.schemas import ItemResult, WindowEnvelope, WindowStatus
from src.transport.mock_receiver import receive_result


class TransientDeliveryError(Exception):
    """Временная ошибка доставки, для которой разрешён повтор."""


class PermanentDeliveryError(Exception):
    """Неисправимая ошибка доставки, которую повторять нельзя."""


@dataclass(frozen=True)
class RetryPolicy:
    """Ограниченная политика повторных попыток доставки."""

    max_attempts: int = 3
    initial_backoff_seconds: float = 0.1
    backoff_multiplier: float = 2.0
    max_backoff_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts должен быть не меньше 1")
        if self.initial_backoff_seconds < 0:
            raise ValueError(
                "initial_backoff_seconds не может быть отрицательным"
            )
        if self.backoff_multiplier < 1:
            raise ValueError("backoff_multiplier должен быть не меньше 1")
        if self.max_backoff_seconds < 0:
            raise ValueError("max_backoff_seconds не может быть отрицательным")

    def delay_before_attempt(self, attempt: int) -> float:
        """Возвращает задержку перед попыткой с номером больше единицы."""
        delay = self.initial_backoff_seconds * (
            self.backoff_multiplier ** (attempt - 2)
        )
        return min(delay, self.max_backoff_seconds)


@dataclass(frozen=True)
class DeliveryMetrics:
    attempted: int = 0
    accepted: int = 0
    duplicates: int = 0
    skipped: int = 0
    retries: int = 0
    transient_failures: int = 0
    permanent_failures: int = 0
    delivery_latency_seconds_total: float = 0.0


class PublishOutcome(str, Enum):
    SENT = "SENT"
    SUPPRESSED_DUPLICATE = "SUPPRESSED_DUPLICATE"
    REJECTED_NOT_READY = "REJECTED_NOT_READY"


class Publisher:
    """Локальная доставка результатов прогнозирования."""

    _METRIC_NAMES = tuple(DeliveryMetrics.__dataclass_fields__)

    def __init__(
        self,
        db_path: str | Path,
        *,
        receiver: Callable[[dict, WindowEnvelope], ItemResult] = receive_result,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
        logger: logging.Logger | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.receiver = receiver
        self.retry_policy = retry_policy or RetryPolicy()
        self.sleep = sleep
        self.clock = clock
        self.logger = logger or logging.getLogger(__name__)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Создаёт таблицу принятых результатов."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS accepted_results (
                    idempotency_key TEXT PRIMARY KEY NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS delivery_metrics (
                    name TEXT PRIMARY KEY NOT NULL,
                    value REAL NOT NULL DEFAULT 0
                )
            """)
            conn.executemany(
                """
                INSERT INTO delivery_metrics (name, value)
                VALUES (?, 0)
                ON CONFLICT(name) DO NOTHING
                """,
                ((name,) for name in self._METRIC_NAMES),
            )
            conn.commit()

    def _increment_metric(
        self,
        name: str,
        amount: int | float = 1,
        *,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        if name not in self._METRIC_NAMES:
            raise ValueError(f"Неизвестная метрика доставки: {name}")

        if conn is not None:
            conn.execute(
                "UPDATE delivery_metrics SET value = value + ? WHERE name = ?",
                (amount, name),
            )
            return

        with closing(sqlite3.connect(self.db_path)) as metric_conn:
            with metric_conn:
                self._increment_metric(name, amount, conn=metric_conn)

    def _log(self, event: str, **fields: object) -> None:
        """Пишет структурированное событие без содержимого payload."""
        record = {"component": "publisher", "event": event, **fields}
        self.logger.info(
            json.dumps(record, ensure_ascii=False, sort_keys=True)
        )

    def _receive_with_retry(
        self,
        payload: dict,
        window: WindowEnvelope,
    ) -> tuple[ItemResult, float]:
        delivery_started_at = self.clock()

        for attempt in range(1, self.retry_policy.max_attempts + 1):
            try:
                result = self.receiver(payload, window)
            except TransientDeliveryError as error:
                self._increment_metric("transient_failures")
                exhausted = attempt == self.retry_policy.max_attempts
                self._log(
                    "delivery_transient_failure",
                    attempt=attempt,
                    error_type=type(error).__name__,
                    exhausted=exhausted,
                    max_attempts=self.retry_policy.max_attempts,
                )
                if exhausted:
                    delivery_latency = self.clock() - delivery_started_at
                    self._increment_metric(
                        "delivery_latency_seconds_total",
                        delivery_latency,
                    )
                    raise

                delay = self.retry_policy.delay_before_attempt(attempt + 1)
                self._increment_metric("retries")
                self._log(
                    "delivery_retry_scheduled",
                    attempt=attempt + 1,
                    delay_seconds=delay,
                    max_attempts=self.retry_policy.max_attempts,
                )
                self.sleep(delay)
            except (PermanentDeliveryError, ValueError, AssertionError) as error:
                delivery_latency = self.clock() - delivery_started_at
                self._increment_metric(
                    "delivery_latency_seconds_total",
                    delivery_latency,
                )
                self._increment_metric("permanent_failures")
                self._log(
                    "delivery_permanent_failure",
                    attempt=attempt,
                    error_type=type(error).__name__,
                )
                raise
            else:
                delivery_latency = self.clock() - delivery_started_at
                return result, delivery_latency

        raise RuntimeError("Недостижимое состояние цикла retry")

    def publish(
        self,
        payload: dict,
        window: WindowEnvelope,
    ) -> PublishOutcome:
        """Сохраняет корректный прогноз, исключая дубликаты."""
        self._increment_metric("attempted")
        result, delivery_latency = self._receive_with_retry(payload, window)

        if result.status != WindowStatus.READY:
            self._increment_metric("skipped")
            self._increment_metric(
                "delivery_latency_seconds_total",
                delivery_latency,
            )
            self._log(
                "delivery_skipped",
                status=result.status.value,
                delivery_latency_seconds=delivery_latency,
            )
            return PublishOutcome.REJECTED_NOT_READY

        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO accepted_results (idempotency_key, payload)
                    VALUES (?, ?)
                    ON CONFLICT(idempotency_key) DO NOTHING
                    """,
                    (
                        result.idempotency_key,
                        result.model_dump_json(),
                    ),
                )
                inserted = cursor.rowcount == 1
                outcome_metric = "accepted" if inserted else "duplicates"
                self._increment_metric(outcome_metric, conn=conn)
                self._increment_metric(
                    "delivery_latency_seconds_total",
                    delivery_latency,
                    conn=conn,
                )

        if inserted:
            self._log(
                "delivery_accepted",
                status=result.status.value,
                delivery_latency_seconds=delivery_latency,
            )
            return PublishOutcome.SENT

        self._log(
            "delivery_duplicate",
            status=result.status.value,
            delivery_latency_seconds=delivery_latency,
        )

        return PublishOutcome.SUPPRESSED_DUPLICATE

    def count_results(self) -> int:
        """Возвращает количество принятых результатов."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM accepted_results"
            ).fetchone()[0]

    def get_metrics(self) -> DeliveryMetrics:
        """Возвращает накопленные диагностические метрики доставки."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT name, value FROM delivery_metrics"
            ).fetchall()

        values = {name: value for name, value in rows}
        return DeliveryMetrics(
            **{
                name: (
                    float(values.get(name, 0))
                    if name == "delivery_latency_seconds_total"
                    else int(values.get(name, 0))
                )
                for name in self._METRIC_NAMES
            }
        )
