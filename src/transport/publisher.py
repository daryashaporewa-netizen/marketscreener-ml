import sqlite3
from contextlib import closing
from pathlib import Path

from schemas import WindowEnvelope, WindowStatus
from src.transport.mock_receiver import receive_result


class Publisher:
    """Локальная доставка результатов прогнозирования."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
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
            conn.commit()

    def publish(
        self,
        payload: dict,
        window: WindowEnvelope,
    ) -> bool:
        """Сохраняет корректный прогноз, исключая дубликаты."""
        result = receive_result(payload, window)

        if result.status != WindowStatus.READY:
            return False

        with closing(sqlite3.connect(self.db_path)) as conn:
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
            conn.commit()

            return cursor.rowcount == 1

    def count_results(self) -> int:
        """Возвращает количество принятых результатов."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM accepted_results"
            ).fetchone()[0]