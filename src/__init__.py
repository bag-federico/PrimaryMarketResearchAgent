"""Primary Market Research Voice Agent."""

import logging

logger = logging.getLogger("market-research")


def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """Configure the application logger.

    Args:
        level: Logging level name (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional file path to also write logs to.
    """
    level = getattr(logging, level.upper(), logging.INFO)

    # Console handler — human-readable
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(console)

    # File handler — JSON for machine parsing
    if log_file:
        import json

        class JsonFormatter(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                return json.dumps(
                    {
                        "level": record.levelname,
                        "message": record.getMessage(),
                        "logger": record.name,
                        "extra": getattr(record, "extra", {}),
                    }
                )

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(JsonFormatter())
        logger.addHandler(file_handler)

    logger.setLevel(level)
