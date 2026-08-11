"""Central Loguru configuration for end-to-end error capture."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from loguru import logger

_CONFIGURED = False


class InterceptHandler(logging.Handler):
    """Forward stdlib logging (openai, databricks, urllib3, etc.) into Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def setup_logging(
    level: str | None = None,
    log_dir: str | Path = "logs",
    *,
    intercept_stdlib: bool = True,
) -> None:
    """
    Configure Loguru once for the process.

    - Console sink: human-readable, full exceptions
    - Rotating file sink: complete backtraces + diagnose for post-mortems
    - Stdlib intercept: third-party libraries use the same sinks
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    import os

    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger.remove()

    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    file_format = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
        "{process.id} | {thread.name} | "
        "{name}:{function}:{line} | {message}"
    )

    logger.add(
        sys.stderr,
        level=level,
        format=console_format,
        backtrace=True,
        diagnose=True,
        enqueue=False,
    )
    logger.add(
        log_path / "zydus_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        format=file_format,
        rotation="10 MB",
        retention="14 days",
        compression="zip",
        backtrace=True,
        diagnose=True,
        enqueue=True,
    )
    # Dedicated error file — only WARNING+ with full exception context
    logger.add(
        log_path / "zydus_errors_{time:YYYY-MM-DD}.log",
        level="WARNING",
        format=file_format,
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        backtrace=True,
        diagnose=True,
        enqueue=True,
    )

    if intercept_stdlib:
        logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
        for noisy in ("urllib3", "httpcore", "httpx", "openai", "databricks"):
            logging.getLogger(noisy).setLevel(logging.INFO)

    _CONFIGURED = True
    logger.info(
        "Logging initialized | level={} | log_dir={}",
        level,
        log_path.resolve(),
    )


def get_logger(name: str | None = None):
    """Return a Loguru logger bound with a module name for easier filtering."""
    if name:
        return logger.bind(module=name)
    return logger
