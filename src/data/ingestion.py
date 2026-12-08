
import pandas as pd

from pathlib import Path
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException
from src.utils.common import read_yaml


# Initialize logger
logger = get_logger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Load project configuration
CONFIG = read_yaml()


# Configuration
@dataclass
class DataIngestionConfig:

    raw_data_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["raw_data_path"]
    )

    train_data_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["train_data_path"]
    )

    test_data_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["test_data_path"]
    )

    test_size: float = CONFIG["data"]["test_size"]

    random_state: int = CONFIG["project"]["random_state"]


# Data Ingestion Component
class DataIngestion:

    def __init__(self, config: DataIngestionConfig = None):

        self.config = config or DataIngestionConfig()


    # Load raw dataset
    def load_data(self):

        try:
            logger.info("Starting data loading")

            if not self.config.raw_data_path.exists():
                raise FileNotFoundError(
                    f"Dataset not found: {self.config.raw_data_path}"
                )

            df = pd.read_csv(self.config.raw_data_path)

            logger.info(
                f"Dataset loaded successfully. Shape: {df.shape}"
            )

            return df

        except Exception as e:

            logger.exception("Data loading failed")

            raise ProjectException(
                "Unable to load raw dataset",
                original_error=e
            ) from e


    # Split dataset into train and test
    def split_data(self, df: pd.DataFrame):

        try:
            logger.info("Starting train-test split")

            target_column = CONFIG["data"]["target_column"]

            if target_column not in df.columns:
                raise ValueError(
                    f"Target column '{target_column}' not found in dataset"
                )

            train_set, test_set = train_test_split(
                df,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=df[target_column]
            )

            # Create interim directory
            self.config.train_data_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            self.config.test_data_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save datasets
            train_set.to_csv(
                self.config.train_data_path,
                index=False
            )

            test_set.to_csv(
                self.config.test_data_path,
                index=False
            )

            logger.info(
                f"Training data saved: {train_set.shape}"
            )

            logger.info(
                f"Testing data saved: {test_set.shape}"
            )

            return (
                self.config.train_data_path,
                self.config.test_data_path
            )

        except Exception as e:

            logger.exception("Train-test splitting failed")

            raise ProjectException(
                "Unable to split dataset",
                original_error=e
            ) from e


    # Main orchestration method
    def initiate_data_ingestion(self):

        logger.info("Data ingestion pipeline started")

        df = self.load_data()

        train_path, test_path = self.split_data(df)

        logger.info("Data ingestion pipeline completed successfully")

        return train_path, test_path


if __name__ == "__main__":

    ingestion = DataIngestion()

    train_path, test_path = ingestion.initiate_data_ingestion()

    print("Training data:", train_path)
    print("Testing data:", test_path)
