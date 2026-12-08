
from pathlib import Path
import json

import yaml

from src.utils.exceptions import ProjectException
from src.utils.logger import get_logger


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def read_yaml(path: Path = CONFIG_PATH) -> dict:
    """
    Read a YAML configuration file and return its contents.
    """
    try:
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Configuration file must contain a YAML mapping.")

        logger.info("Configuration loaded successfully: %s", path)
        return config

    except Exception as error:
        logger.exception("Failed to load configuration.")
        raise ProjectException(
            "Error while reading YAML configuration", error
        ) from error


def create_directories(paths: list[str | Path]) -> None:
    """
    Create directories if they do not already exist.
    """
    try:
        for path in paths:
            directory = Path(path)

            if not directory.is_absolute():
                directory = PROJECT_ROOT / directory

            directory.mkdir(parents=True, exist_ok=True)

        logger.info("Directories created successfully.")

    except Exception as error:
        logger.exception("Failed to create directories.")
        raise ProjectException(
            "Error while creating directories", error
        ) from error


def save_json(path: Path, data: dict) -> None:
    """
    Save a Python dictionary as a JSON file.
    """
    try:
        path = Path(path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

        logger.info("JSON file saved successfully: %s", path)

    except Exception as error:
        logger.exception("Failed to save JSON file.")
        raise ProjectException(
            "Error while saving JSON file", error
        ) from error


def load_json(path: Path) -> dict:
    """
    Load a JSON file and return its contents.
    """
    try:
        path = Path(path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        logger.info("JSON file loaded successfully: %s", path)
        return data

    except Exception as error:
        logger.exception("Failed to load JSON file.")
        raise ProjectException(
            "Error while loading JSON file", error
        ) from error
