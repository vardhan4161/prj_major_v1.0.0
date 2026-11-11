"""
Structured logging configuration for Indian Legal Agentic RAG.

Uses structlog for structured JSON logging with context.
"""

import sys
import logging
from pathlib import Path
from typing import Any

import structlog
from structlog.types import EventDict, WrappedLogger


def add_log_level(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """Add log level to event dict."""
    event_dict["level"] = method_name.upper()
    return event_dict


def add_timestamp(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """Add ISO timestamp to event dict."""
    from datetime import datetime, timezone
    event_dict["timestamp"] = datetime.now(timezone.utc).isoformat()
    return event_dict


def add_service_info(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """Add service information to event dict."""
    event_dict["service"] = "indian-legal-agentic-rag"
    event_dict["version"] = "0.1.0"
    return event_dict


def configure_logging(
    log_level: str = "INFO",
    log_format: str = "json",
    log_file: str | None = None,
) -> None:
    """
    Configure structured logging.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_format: Output format ("json" or "console")
        log_file: Optional log file path
    """
    import platform

    # Force UTF-8 encoding on Windows
    if platform.system() == "Windows":
        import os
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")
        # Reconfigure stdout/stderr for UTF-8 if possible
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")

    # Standard library logging setup
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )

    # Processors for structlog
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        add_log_level,
        add_timestamp,
        add_service_info,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
    ]

    if log_format == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        # Disable colors on Windows to avoid encoding issues
        use_colors = platform.system() != "Windows"
        processors.append(structlog.dev.ConsoleRenderer(colors=use_colors))

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, log_level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # If log file specified, also add file handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
        file_formatter = logging.Formatter("%(message)s")
        file_handler.setFormatter(file_formatter)

        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a structured logger instance."""
    return structlog.get_logger(name)


class LogContext:
    """Context manager for adding structured context to logs."""

    def __init__(self, **kwargs: Any):
        self.context = kwargs
        self.token = None

    def __enter__(self) -> "LogContext":
        self.token = structlog.contextvars.bind_contextvars(**self.context)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.token:
            structlog.contextvars.unbind_contextvars(*self.context.keys())


def log_function_call(logger: structlog.BoundLogger, func_name: str, **kwargs: Any) -> None:
    """Log a function call with parameters."""
    logger.debug("function_call", function=func_name, params=kwargs)


def log_function_result(logger: structlog.BoundLogger, func_name: str, result: Any, duration_ms: float) -> None:
    """Log a function result with duration."""
    logger.info("function_result", function=func_name, duration_ms=duration_ms, result_type=type(result).__name__)


def log_error(logger: structlog.BoundLogger, error: Exception, context: dict[str, Any] | None = None) -> None:
    """Log an error with context."""
    logger.error(
        "error",
        error_type=type(error).__name__,
        error_message=str(error),
        context=context or {},
        exc_info=True,
    )