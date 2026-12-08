
import numpy as np
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException
from src.utils.common import read_yaml


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load project configuration
CONFIG = read_yaml()


# ============================================================
# 1. PREPROCESSING CONFIGURATION
# ============================================================

@dataclass
class DataPreprocessingConfig:

    target_column: str = CONFIG["data"]["target_column"]

    id_column: str = CONFIG["data"]["id_column"]

    numerical_imputation: str = (
        CONFIG["preprocessing"]["numerical_imputation"]
    )

    numerical_scaling: str = (
        CONFIG["preprocessing"]["numerical_scaling"]
    )

    categorical_imputation: str = (
        CONFIG["preprocessing"]["categorical_imputation"]
    )

    categorical_encoding: str = (
        CONFIG["preprocessing"]["categorical_encoding"]
    )

    handle_unknown: str = (
        CONFIG["preprocessing"]["handle_unknown"]
    )


# ============================================================
# 2. DATA PREPROCESSING COMPONENT
# ============================================================

class DataPreprocessing:

    def __init__(self, config: DataPreprocessingConfig = None):

        self.config = config or DataPreprocessingConfig()

        logger.info("DataPreprocessing initialized")

    # --------------------------------------------------------
    # 2.1 DATA CLEANING
    # --------------------------------------------------------

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:

        try:
            logger.info("Starting data cleaning")

            if not isinstance(df, pd.DataFrame):
                raise TypeError("Input must be a pandas DataFrame")

            if df.empty:
                raise ValueError("Input DataFrame is empty")

            if df.columns.duplicated().any():
                raise ValueError("Duplicate column names detected")

            transformed_df = df.copy()

            # Convert blank TotalCharges values into NaN
            # and convert the column to numeric.
            if "TotalCharges" in transformed_df.columns:

                transformed_df["TotalCharges"] = pd.to_numeric(
                    transformed_df["TotalCharges"].replace(
                        r"^\s*$",
                        np.nan,
                        regex=True
                    ),
                    errors="coerce"
                )

                logger.info(
                    "TotalCharges converted to numeric successfully"
                )

            logger.info("Data cleaning completed successfully")

            return transformed_df

        except Exception as e:

            logger.exception("Data cleaning failed")

            raise ProjectException(
                "Unable to clean dataset",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.2 SEPARATE FEATURES AND TARGET
    # --------------------------------------------------------

    def separate_features_target(self, df: pd.DataFrame):

        try:
            logger.info("Separating features and target")

            target_column = self.config.target_column
            id_column = self.config.id_column

            if target_column not in df.columns:
                raise ValueError(
                    f"Target column '{target_column}' is missing"
                )

            if df[target_column].isnull().any():
                raise ValueError(
                    "Target column contains missing values"
                )

            X = df.drop(columns=[target_column])

            y = df[target_column].copy()

            # Remove customer ID from model features.
            if id_column in X.columns:

                X = X.drop(columns=[id_column])

            if X.empty:
                raise ValueError("No feature columns available")

            logger.info(
                f"Features shape: {X.shape}, "
                f"Target shape: {y.shape}"
            )

            return X, y

        except Exception as e:

            logger.exception("Feature-target separation failed")

            raise ProjectException(
                "Unable to separate features and target",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.3 IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
    # --------------------------------------------------------

    def get_feature_columns(self, X: pd.DataFrame):

        try:
            logger.info("Identifying feature columns")

            if not isinstance(X, pd.DataFrame):
                raise TypeError(
                    "Features must be provided as a pandas DataFrame"
                )

            if X.empty:
                raise ValueError("Feature DataFrame is empty")

            numerical_columns = X.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_columns = X.select_dtypes(
                include=["object", "category", "string", "bool"]
            ).columns.tolist()

            supported_columns = (
                numerical_columns + categorical_columns
            )

            unsupported_columns = [
                column
                for column in X.columns
                if column not in supported_columns
            ]

            if unsupported_columns:
                raise ValueError(
                    f"Unsupported feature columns: {unsupported_columns}"
                )

            if not numerical_columns and not categorical_columns:
                raise ValueError(
                    "No numerical or categorical features found"
                )

            logger.info(
                f"Numerical columns: {numerical_columns}"
            )

            logger.info(
                f"Categorical columns: {categorical_columns}"
            )

            return numerical_columns, categorical_columns

        except Exception as e:

            logger.exception("Feature column identification failed")

            raise ProjectException(
                "Unable to identify feature columns",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.4 CREATE PREPROCESSING PIPELINE
    # --------------------------------------------------------

    def create_preprocessor(
        self,
        numerical_columns,
        categorical_columns
    ):

        try:
            logger.info("Creating preprocessing pipelines")

            # Supported numerical imputation strategies
            numerical_imputation_strategies = {
                "mean",
                "median",
                "most_frequent"
            }

            if self.config.numerical_imputation not in (
                numerical_imputation_strategies
            ):
                raise ValueError(
                    "Unsupported numerical imputation strategy: "
                    f"{self.config.numerical_imputation}"
                )

            # Supported categorical imputation strategies
            categorical_imputation_strategies = {
                "most_frequent",
                "constant"
            }

            if self.config.categorical_imputation not in (
                categorical_imputation_strategies
            ):
                raise ValueError(
                    "Unsupported categorical imputation strategy: "
                    f"{self.config.categorical_imputation}"
                )

            # Supported scalers
            scalers = {
                "StandardScaler": StandardScaler
            }

            if self.config.numerical_scaling not in scalers:
                raise ValueError(
                    "Unsupported numerical scaler: "
                    f"{self.config.numerical_scaling}"
                )

            # Supported encoders
            encoders = {
                "OneHotEncoder": OneHotEncoder
            }

            if self.config.categorical_encoding not in encoders:
                raise ValueError(
                    "Unsupported categorical encoder: "
                    f"{self.config.categorical_encoding}"
                )

            # Numerical pipeline
            numerical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy=self.config.numerical_imputation
                        )
                    ),
                    (
                        "scaler",
                        scalers[self.config.numerical_scaling]()
                    )
                ]
            )

            # Categorical pipeline
            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy=self.config.categorical_imputation
                        )
                    ),
                    (
                        "encoder",
                        encoders[self.config.categorical_encoding](
                            handle_unknown=self.config.handle_unknown,
                            sparse_output=False
                        )
                    )
                ]
            )

            transformers = []

            if numerical_columns:

                transformers.append(
                    (
                        "numerical",
                        numerical_pipeline,
                        numerical_columns
                    )
                )

            if categorical_columns:

                transformers.append(
                    (
                        "categorical",
                        categorical_pipeline,
                        categorical_columns
                    )
                )

            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder="drop"
            )

            logger.info(
                "Preprocessing pipelines created successfully"
            )

            return preprocessor

        except Exception as e:

            logger.exception("Preprocessor creation failed")

            raise ProjectException(
                "Unable to create preprocessor",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.5 INITIATE COMPLETE PREPROCESSING PIPELINE
    # --------------------------------------------------------

    def initiate_data_preprocessing(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame
    ):

        try:
            logger.info("Data preprocessing pipeline started")

            # Step 1: Clean both datasets
            train_df = self.clean_data(train_df)

            test_df = self.clean_data(test_df)

            # Step 2: Separate features and targets
            X_train, y_train = (
                self.separate_features_target(train_df)
            )

            X_test, y_test = (
                self.separate_features_target(test_df)
            )

            # Step 3: Ensure identical feature columns and order
            if list(X_train.columns) != list(X_test.columns):

                raise ValueError(
                    "Training and testing feature columns do not match"
                )

            # Step 4: Identify feature types using training data
            numerical_columns, categorical_columns = (
                self.get_feature_columns(X_train)
            )

            # Step 5: Create an unfitted preprocessor
            preprocessor = self.create_preprocessor(
                numerical_columns,
                categorical_columns
            )

            # Step 6: Fit ONLY on training data
            X_train_processed = preprocessor.fit_transform(
                X_train
            )

            # Step 7: Transform test data using training parameters
            X_test_processed = preprocessor.transform(
                X_test
            )

            # Step 8: Validate transformed outputs
            if np.isnan(X_train_processed).any():
                raise ValueError(
                    "Missing values remain in processed training data"
                )

            if np.isnan(X_test_processed).any():
                raise ValueError(
                    "Missing values remain in processed testing data"
                )

            logger.info(
                f"Processed training shape: {X_train_processed.shape}"
            )

            logger.info(
                f"Processed testing shape: {X_test_processed.shape}"
            )

            logger.info(
                "Data preprocessing pipeline completed successfully"
            )

            return (
                X_train_processed,
                X_test_processed,
                y_train,
                y_test,
                preprocessor
            )

        except Exception as e:

            logger.exception(
                "Data preprocessing pipeline failed"
            )

            raise ProjectException(
                "Unable to execute data preprocessing pipeline",
                original_error=e
            ) from e
