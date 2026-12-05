
import numpy as np
import pandas as pd

from src.utils.exceptions import ProjectException
from src.utils.logger import get_logger


logger = get_logger(__name__)


class FeatureEngineering:

    def __init__(self):
        logger.info("FeatureEngineering initialized")

    # --------------------------------------------------
    # 1. CREATE TENURE GROUP
    # --------------------------------------------------

    def create_tenure_group(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Starting tenure group feature creation")

            if "tenure" not in df.columns:
                raise ValueError("tenure column is missing")

            if not pd.api.types.is_numeric_dtype(df["tenure"]):
                raise TypeError("tenure column must be numeric")

            transformed_df = df.copy()

            transformed_df["TenureGroup"] = pd.cut(
                transformed_df["tenure"],
                bins=[-0.001, 6, 24, np.inf],
                labels=["New", "Medium", "Long-term"],
                right=True,
            )

            logger.info("Tenure group feature created successfully")

            return transformed_df

        except Exception as e:
            logger.exception("Tenure group feature creation failed")

            raise ProjectException(
                "Unable to create tenure group feature",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2. CREATE SERVICE COUNT
    # --------------------------------------------------

    def create_service_count(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Starting service count feature creation")

            service_columns = [
                "PhoneService",
                "MultipleLines",
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
            ]

            missing_cols = [
                col for col in service_columns if col not in df.columns
            ]

            if missing_cols:
                raise ValueError(
                    f"Missing required service columns: {missing_cols}"
                )

            transformed_df = df.copy()

            transformed_df["ServiceCount"] = (
                transformed_df[service_columns] == "Yes"
            ).sum(axis=1)

            logger.info("Service count feature created successfully")

            return transformed_df

        except Exception as e:
            logger.exception("Service count feature creation failed")

            raise ProjectException(
                "Unable to create service count feature",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 3. CREATE FAMILY INDICATOR
    # --------------------------------------------------

    def create_family_indicator(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Starting family indicator feature creation")

            required_cols = ["Partner", "Dependents"]

            missing_cols = [
                col for col in required_cols if col not in df.columns
            ]

            if missing_cols:
                raise ValueError(
                    f"Missing required columns: {missing_cols}"
                )

            transformed_df = df.copy()

            transformed_df["FamilyIndicator"] = (
                (transformed_df["Partner"] == "Yes")
                | (transformed_df["Dependents"] == "Yes")
            ).astype(int)

            logger.info("Family indicator feature created successfully")

            return transformed_df

        except Exception as e:
            logger.exception("Family indicator feature creation failed")

            raise ProjectException(
                "Unable to create family indicator feature",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 4. CREATE CONTRACT INDICATOR
    # --------------------------------------------------

    def create_contract_indicator(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Starting contract indicator feature creation")

            if "Contract" not in df.columns:
                raise ValueError("Contract column is missing")

            valid_contracts = {
                "Month-to-month",
                "One year",
                "Two year"
            }

            invalid_values = (
                set(df["Contract"].dropna().unique()) - valid_contracts
            )

            missing_count = int(df["Contract"].isna().sum())

            if invalid_values or missing_count:
                raise ValueError(
                    "Unexpected or missing values found in Contract column. "
                    f"Invalid values: {invalid_values}. "
                    f"Missing values: {missing_count}"
                )

            transformed_df = df.copy()

            transformed_df["ContractIndicator"] = (
                transformed_df["Contract"] == "Month-to-month"
            ).astype(int)

            logger.info("Contract indicator feature created successfully")

            return transformed_df

        except Exception as e:
            logger.exception("Contract indicator feature creation failed")

            raise ProjectException(
                "Unable to create contract indicator feature",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 5. INITIATE COMPLETE FEATURE ENGINEERING PIPELINE
    # --------------------------------------------------

    def initiate_feature_engineering(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        try:
            logger.info("Feature engineering pipeline started")

            if df.empty:
                raise ValueError("Input DataFrame is empty")

            transformed_df = self.create_tenure_group(df)

            transformed_df = self.create_service_count(
                transformed_df
            )

            transformed_df = self.create_family_indicator(
                transformed_df
            )

            transformed_df = self.create_contract_indicator(
                transformed_df
            )

            logger.info(
                "Feature engineering pipeline completed successfully"
            )

            logger.info(
                f"Original dataset shape: {df.shape}"
            )

            logger.info(
                f"Engineered dataset shape: {transformed_df.shape}"
            )

            return transformed_df

        except ProjectException:
            logger.exception("Feature engineering pipeline failed")
            raise

        except Exception as e:
            logger.exception("Feature engineering pipeline failed")

            raise ProjectException(
                "Unable to execute feature engineering pipeline",
                original_error=e
            ) from e
