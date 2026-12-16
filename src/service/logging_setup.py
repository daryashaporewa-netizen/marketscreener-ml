
from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any

_SECRET_KEY_RE = re.compile(r"(token|key|password|secret|authorization|credential|api[-_]?key)", re.IGNORECASE)
MASK = "***"


def mask_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (MASK if _SECRET_KEY_RE.search(str(k)) else mask_secrets(v))
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [mask_secrets(v) for v in obj]
    return obj


class JsonFormatter(logging.Formatter):

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(mask_secrets(extra))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class PlainFormatter(logging.Formatter):

    def format(self, record: logging.LogRecord) -> str:
        base = f"{recordasctime(record)} {record.levelname:<7} {record.name}: {record.getMessage()}"
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            base += f" | {json.dumps(mask_secrets(extra), ensure_ascii=False, default=str)}"
        if record.exc_info:
            base += f"\n{self.formatException(record.exc_info)}"
        return base


def recordasctime(record: logging.LogRecord) -> str:
    import time
    return time.strftime("%H:%M:%S", time.localtime(record.created))


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    root = logging.getLogger("service")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    if fmt == "plain":
        handler.setFormatter(PlainFormatter())
    else:
        handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.propagate = False


def log_event(logger: logging.Logger, level: int, message: str, **fields: Any) -> None:
    logger.log(level, message, extra={"fields": fields})
