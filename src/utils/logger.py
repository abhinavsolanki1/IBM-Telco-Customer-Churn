
import logging
from pathlib import Path

import yaml


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def get_logging_config():

    default_config = {
        "directory": "logs",
        "filename": "project.log",
        "level": "INFO"
    }

    try:

        if not CONFIG_PATH.exists():
            return default_config

        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        logging_config = config.get("logging", {})

        return {
            "directory": logging_config.get(
                "directory",
                default_config["directory"]
            ),
            "filename": logging_config.get(
                "filename",
                default_config["filename"]
            ),
            "level": logging_config.get(
                "level",
                default_config["level"]
            )
        }

    except Exception:
        return default_config


# ==================================================
# 2. LOGGER CONFIGURATION
# ==================================================

def get_logger(name: str) -> logging.Logger:

    logging_config = get_logging_config()

    log_directory = PROJECT_ROOT / logging_config["directory"]

    log_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    log_file_path = log_directory / logging_config["filename"]

    # Validate configured logging level

    log_level = getattr(
        logging,
        str(logging_config["level"]).upper(),
        logging.INFO
    )

    if not isinstance(log_level, int):
        log_level = logging.INFO

    # Retrieve named logger

    logger = logging.getLogger(name)

    # Avoid duplicate handlers

    if logger.handlers:
        return logger

    logger.setLevel(log_level)

    logger.propagate = False

    # Common log format

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s - %(name)s - "
            "%(levelname)s - %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler

    file_handler = logging.FileHandler(
        log_file_path,
        encoding="utf-8"
    )

    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    # Console handler

    console_handler = logging.StreamHandler()

    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    # Attach handlers

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
