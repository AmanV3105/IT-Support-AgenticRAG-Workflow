
import logging
import logging.config
from pathlib import Path

from backend.app.core.config import get_settings

settings = get_settings()


def setup_logging():

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_level = (
        logging.DEBUG
        if settings.app_env == "development"
        else logging.INFO
    )

    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,

        "formatters": {
            "standard": {
                "format": (
                    "%(asctime)s | "
                    "%(levelname)s | "
                    "%(name)s | "
                    "%(message)s"
                ),
            },
        },

        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "standard",
                "level": log_level,
            },

            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "filename": str(log_dir / "app.log"),
                "maxBytes": 5 * 1024 * 1024,
                "backupCount": 3,
                "formatter": "standard",
                "level": log_level,
                "encoding": "utf-8",
            },
        },

        "root": {
            "handlers": ["console", "file"],
            "level": log_level,
        },
    }

    logging.config.dictConfig(logging_config)
