
import pandas as pd

from dataclasses import dataclass

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException
from src.utils.common import read_yaml


# Initialize logger
logger = get_logger(__name__)

# Load project configuration
CONFIG = read_yaml()


# Configuration
@dataclass
class DataValidationConfig:

    expected_columns: tuple = tuple(
        CONFIG["validation"]["expected_columns"]
    )

    expected_numeric_columns: tuple = tuple(
        CONFIG["validation"]["expected_numeric_columns"]
    )

    target_column: str = CONFIG["data"]["target_column"]

    id_column: str = CONFIG["data"]["id_column"]

    allowed_target_values: tuple = tuple(
        CONFIG["validation"]["allowed_target_values"]
    )

    missing_value_threshold: float = (
        CONFIG["validation"]["missing_value_threshold"]
    )


# Data Validation Component
class DataValidation:

    def __init__(self, config: DataValidationConfig = None):

        self.config = config or DataValidationConfig()

    # 1. Column validation
    def validate_columns(self, df: pd.DataFrame):

        try:
            logger.info("Starting column validation")

            actual_columns = set(df.columns)
            expected_columns = set(self.config.expected_columns)

            missing_columns = expected_columns - actual_columns
            extra_columns = actual_columns - expected_columns

            if missing_columns:
                raise ValueError(
                    f"Missing required columns: {missing_columns}"
                )

            if extra_columns:
                logger.warning(
                    f"Unexpected columns found: {extra_columns}"
                )

            logger.info("Column validation completed successfully")

            return True

        except Exception as e:

            logger.exception("Column validation failed")

            raise ProjectException(
                "Column validation failed",
                original_error=e
            ) from e

    # 2. Missing value validation
    def validate_missing_values(self, df: pd.DataFrame):

        try:
            logger.info("Starting missing value validation")

            missing_report = {}

            for column in self.config.expected_columns:

                if column not in df.columns:
                    continue

                missing_percentage = df[column].isnull().mean()

                missing_report[column] = missing_percentage * 100

                if missing_percentage > self.config.missing_value_threshold:

                    raise ValueError(
                        f"Column '{column}' has "
                        f"{missing_percentage * 100:.2f}% missing values, "
                        f"which exceeds the threshold of "
                        f"{self.config.missing_value_threshold * 100:.2f}%"
                    )

            logger.info("Missing value validation completed successfully")

            return missing_report

        except Exception as e:

            logger.exception("Missing value validation failed")

            raise ProjectException(
                "Missing value validation failed",
                original_error=e
            ) from e

    # 3. Datatype validation
    def validate_datatypes(self, df: pd.DataFrame):

        try:
            logger.info("Starting datatype validation")

            for column in self.config.expected_numeric_columns:

                if column not in df.columns:
                    continue

                actual_dtype = df[column].dtype

                if not pd.api.types.is_numeric_dtype(actual_dtype):

                    if column == "TotalCharges":

                        logger.warning(
                            f"{column} contains non-numeric data. "
                            "It requires conversion during preprocessing."
                        )

                    else:

                        raise TypeError(
                            f"{column} should be numeric, "
                            f"but found {actual_dtype}"
                        )

                else:

                    logger.info(
                        f"{column} datatype is valid: {actual_dtype}"
                    )

            logger.info("Datatype validation completed")

            return True

        except Exception as e:

            logger.exception("Datatype validation failed")

            raise ProjectException(
                "Datatype validation failed",
                original_error=e
            ) from e

    # 4. Primary key validation
    def validate_primary_key(self, df: pd.DataFrame):

        try:
            logger.info("Starting primary key validation")

            id_column = self.config.id_column

            if id_column not in df.columns:

                raise ValueError(
                    f"{id_column} column is missing"
                )

            if df[id_column].isnull().any():

                raise ValueError(
                    f"{id_column} contains missing values"
                )

            duplicates = df.duplicated(
                subset=[id_column],
                keep=False
            )

            if duplicates.any():

                duplicate_ids = df.loc[
                    duplicates, id_column
                ].unique()

                raise ValueError(
                    f"Duplicate IDs found: {duplicate_ids}"
                )

            logger.info("Primary key validation completed successfully")

            return True

        except Exception as e:

            logger.exception("Primary key validation failed")

            raise ProjectException(
                "Primary key validation failed",
                original_error=e
            ) from e

    # 5. Duplicate row validation
    def validate_duplicate_rows(self, df: pd.DataFrame):

        try:
            logger.info("Starting duplicate row validation")

            duplicates = df.duplicated(keep=False)

            if duplicates.any():

                duplicate_count = duplicates.sum()

                raise ValueError(
                    f"Found {duplicate_count} rows involved in duplicates"
                )

            logger.info("Duplicate row validation completed successfully")

            return True

        except Exception as e:

            logger.exception("Duplicate row validation failed")

            raise ProjectException(
                "Duplicate row validation failed",
                original_error=e
            ) from e

    # 6. Target variable validation
    def validate_target(self, df: pd.DataFrame):

        try:
            logger.info("Starting target variable validation")

            if df.empty:

                raise ValueError(
                    "Input DataFrame is empty"
                )

            target = self.config.target_column

            if target not in df.columns:

                raise ValueError(
                    f"Target column '{target}' is missing"
                )

            if df[target].isnull().any():

                raise ValueError(
                    f"Target column '{target}' contains missing values"
                )

            unique_values = set(df[target].unique())

            allowed_values = set(self.config.allowed_target_values)

            if not unique_values.issubset(allowed_values):

                raise ValueError(
                    f"Unexpected target values: "
                    f"{unique_values - allowed_values}"
                )

            class_counts = df[target].value_counts()

            if len(class_counts) != len(allowed_values):

                raise ValueError(
                    f"Both target classes are not represented. "
                    f"Counts: {class_counts.to_dict()}"
                )

            logger.info(
                f"Target validation successful. "
                f"Class distribution: {class_counts.to_dict()}"
            )

            return True

        except Exception as e:

            logger.exception("Target variable validation failed")

            raise ProjectException(
                "Target variable validation failed",
                original_error=e
            ) from e

    # 7. Validate one complete dataset
    def validate_dataset(
        self,
        df: pd.DataFrame,
        dataset_name: str
    ):

        try:
            logger.info(f"Validating {dataset_name} dataset")

            if df.empty:

                raise ValueError(
                    f"{dataset_name} dataset is empty"
                )

            self.validate_columns(df)

            self.validate_datatypes(df)

            missing_report = self.validate_missing_values(df)

            self.validate_primary_key(df)

            self.validate_duplicate_rows(df)

            self.validate_target(df)

            logger.info(
                f"{dataset_name} dataset validation successful"
            )

            return {
                "dataset": dataset_name,
                "missing_values": missing_report,
                "validation_status": "passed"
            }

        except Exception as e:

            logger.exception(
                f"{dataset_name} dataset validation failed"
            )

            raise ProjectException(
                f"{dataset_name} dataset validation failed",
                original_error=e
            ) from e

    # 8. Main validation pipeline
    def initiate_data_validation(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame
    ):

        try:
            logger.info("Data validation pipeline started")

            train_report = self.validate_dataset(
                train_df,
                "training"
            )

            test_report = self.validate_dataset(
                test_df,
                "testing"
            )

            logger.info(
                "Data validation pipeline completed successfully"
            )

            return {
                "training": train_report,
                "testing": test_report
            }

        except Exception as e:

            logger.exception("Data validation pipeline failed")

            raise ProjectException(
                "Data validation pipeline failed",
                original_error=e
            ) from e
