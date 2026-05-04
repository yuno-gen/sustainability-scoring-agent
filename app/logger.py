"""Centralised structured logging.

The :func:`get_logger` helper returns a module-scoped logger pre-configured
with a consistent format. Logging can be switched to JSON via the
``LOG_JSON`` environment variable, which is useful in containerised
deployments.
"""

from __future__ import annotations

import json
import logging
import sys
from logging import Logger
from typing import Any

from app.config import get_settings


class _JSONFormatter(logging.Formatter):
    """Minimal JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key in payload or key.startswith("_"):
                continue
            if key in {"args", "msg", "levelname", "levelno", "pathname", "filename",
                       "module", "exc_info", "exc_text", "stack_info", "lineno",
                       "funcName", "created", "msecs", "relativeCreated", "thread",
                       "threadName", "processName", "process", "name"}:
                continue
            try:
                json.dumps(value)
                payload[key] = value
            except TypeError:
                payload[key] = repr(value)
        return json.dumps(payload, ensure_ascii=False)


_CONFIGURED = False


def _configure_root_logger() -> None:
    """Configure the root logger exactly once."""

    global _CONFIGURED
    if _CONFIGURED:
        return

    settings = get_settings()
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())

    handler = logging.StreamHandler(stream=sys.stdout)
    if settings.log_json:
        handler.setFormatter(_JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    root.handlers = [handler]
    _CONFIGURED = True


def get_logger(name: str) -> Logger:
    """Return a configured logger for ``name``."""

    _configure_root_logger()
    return logging.getLogger(name)
