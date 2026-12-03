
import logging
import os


def get_logger(name: str) -> logging.Logger:

    # Create logs directory if it does not exist
    os.makedirs("logs", exist_ok=True)

    # Create or retrieve a named logger
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers
    if not logger.handlers:

        logger.setLevel(logging.DEBUG)

        # Log format
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # File handler
        file_handler = logging.FileHandler(
            "logs/project.log",
            encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        logger.propagate = False

    return logger
