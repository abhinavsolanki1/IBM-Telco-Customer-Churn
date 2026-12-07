
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataPreprocessingConfig:
    target_column: str = "Churn"
    id_column: str = "customerID"

    preprocessor_path: Path = (
        PROJECT_ROOT / "artifacts" / "preprocessor.pkl"
    )


class DataPreprocessing:

    def __init__(self, config: DataPreprocessingConfig = None):
        self.config = config or DataPreprocessingConfig()
        logger.info("DataPreprocessing initialized")

    # --------------------------------------------------
    # 1. DATA CLEANING
    # --------------------------------------------------

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Starting data cleaning")

            if df.empty:
                raise ValueError("Input DataFrame is empty")

            if "TotalCharges" in df.columns:
                transformed_df = df.copy()

                transformed_df["TotalCharges"] = pd.to_numeric(
                    transformed_df["TotalCharges"]
                    .replace(r"^\s*$", np.nan, regex=True),
                    errors="coerce"
                )

                logger.info(
                    "TotalCharges converted to numeric successfully"
                )

                return transformed_df

            return df.copy()

        except Exception as e:
            logger.exception("Data cleaning failed")

            raise ProjectException(
                "Unable to clean dataset",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2. SEPARATE FEATURES AND TARGET
    # --------------------------------------------------

    def separate_features_target(self, df: pd.DataFrame):

        try:
            logger.info("Separating features and target")

            if self.config.target_column not in df.columns:
                raise ValueError(
                    f"Target column {self.config.target_column} missing"
                )

            if df[self.config.target_column].isnull().any():
                raise ValueError("Target contains missing values")

            X = df.drop(columns=[self.config.target_column])
            y = df[self.config.target_column].copy()

            # Remove customer ID from model features
            if self.config.id_column in X.columns:
                X = X.drop(columns=[self.config.id_column])

            logger.info(
                f"Features shape: {X.shape}, Target shape: {y.shape}"
            )

            return X, y

        except Exception as e:
            logger.exception("Feature-target separation failed")

            raise ProjectException(
                "Unable to separate features and target",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
    # --------------------------------------------------

    def get_feature_columns(self, X: pd.DataFrame):

        try:
            logger.info("Identifying feature columns")

            numerical_columns = X.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_columns = X.select_dtypes(
                include=["object", "category", "string", "bool"]
            ).columns.tolist()

            unsupported_columns = [
                col for col in X.columns
                if col not in numerical_columns + categorical_columns
            ]

            if unsupported_columns:
                raise ValueError(
                    f"Unsupported feature columns: {unsupported_columns}"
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

    # --------------------------------------------------
    # 4. CREATE PREPROCESSING PIPELINE
    # --------------------------------------------------

    def create_preprocessor(
        self,
        numerical_columns,
        categorical_columns
    ):

        try:
            logger.info("Creating preprocessing pipelines")

            numerical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]
            )

            categorical_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(strategy="most_frequent")
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore",sparse_output=False)
                    )
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "numerical",
                        numerical_pipeline,
                        numerical_columns
                    ),
                    (
                        "categorical",
                        categorical_pipeline,
                        categorical_columns
                    )
                ],
                remainder="drop"
            )

            logger.info("Preprocessing pipelines created successfully")

            return preprocessor

        except Exception as e:
            logger.exception("Preprocessor creation failed")

            raise ProjectException(
                "Unable to create preprocessor",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 5. INITIATE COMPLETE PREPROCESSING PIPELINE
    # --------------------------------------------------

    def initiate_data_preprocessing(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame
    ):

        try:
            logger.info("Data preprocessing pipeline started")

            # Clean both datasets
            train_df = self.clean_data(train_df)
            test_df = self.clean_data(test_df)

            # Separate features and targets
            X_train, y_train = self.separate_features_target(train_df)
            X_test, y_test = self.separate_features_target(test_df)

            # Ensure matching feature columns and order
            if list(X_train.columns) != list(X_test.columns):
                raise ValueError(
                    "Training and testing feature columns do not match"
                )

            # Identify feature types using training data
            numerical_columns, categorical_columns = (
                self.get_feature_columns(X_train)
            )

            # Create preprocessor
            preprocessor = self.create_preprocessor(
                numerical_columns,
                categorical_columns
            )

            # Fit only on training data
            X_train_processed = preprocessor.fit_transform(X_train)

            # Transform testing data using training parameters
            X_test_processed = preprocessor.transform(X_test)

            # Create artifact directory
            self.config.preprocessor_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save fitted preprocessor
            joblib.dump(
                preprocessor,
                self.config.preprocessor_path
            )

            logger.info("Preprocessor saved successfully")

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
            logger.exception("Data preprocessing pipeline failed")

            raise ProjectException(
                "Unable to execute data preprocessing pipeline",
                original_error=e
            ) from e
