
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from src.features.preprocessing import DataPreprocessing
from src.features.build_features import FeatureEngineering
from src.utils.common import read_yaml
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = read_yaml()


# ==================================================
# 1. MODEL PREDICTION CONFIGURATION
# ==================================================

@dataclass
class ModelPredictionConfig:

    model_path: Path = (
        PROJECT_ROOT / CONFIG["training"]["best_model_path"]
    )

    classification_threshold: float = (
        CONFIG["prediction"]["classification_threshold"]
    )

    positive_class: str = (
        CONFIG["prediction"]["positive_class"]
    )

    negative_class: str = (
        CONFIG["prediction"]["negative_class"]
    )

    id_column: str = (
        CONFIG["data"]["id_column"]
    )

    target_column: str = (
        CONFIG["data"]["target_column"]
    )

    expected_raw_columns: tuple = tuple(
        column
        for column in CONFIG["validation"]["expected_columns"]
        if column not in (
            CONFIG["data"]["id_column"],
            CONFIG["data"]["target_column"]
        )
    )


# ==================================================
# 2. MODEL PREDICTION COMPONENT
# ==================================================

class ModelPrediction:

    def __init__(self, config: ModelPredictionConfig = None):

        self.config = config or ModelPredictionConfig()

        self.preprocessing = DataPreprocessing()
        self.feature_engineering = FeatureEngineering()

        logger.info("ModelPrediction initialized")

    # --------------------------------------------------
    # 2.1 LOAD TRAINED MODEL
    # --------------------------------------------------

    def load_model(self):

        try:
            logger.info("Loading trained model for prediction")

            if not self.config.model_path.exists():
                raise FileNotFoundError(
                    f"Model not found: {self.config.model_path}"
                )

            model = joblib.load(self.config.model_path)

            if not hasattr(model, "named_steps"):
                raise TypeError(
                    "Loaded model must be a Scikit-learn Pipeline"
                )

            if "preprocessor" not in model.named_steps:
                raise ValueError(
                    "Model pipeline does not contain a preprocessor"
                )

            if "classifier" not in model.named_steps:
                raise ValueError(
                    "Model pipeline does not contain a classifier"
                )

            if not hasattr(model, "predict_proba"):
                raise ValueError(
                    "Model must support probability predictions"
                )

            logger.info(
                "Model loaded successfully: %s",
                self.config.model_path
            )

            return model

        except Exception as e:

            logger.exception("Model loading failed")

            raise ProjectException(
                "Unable to load model for prediction",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.2 VALIDATE AND PREPARE INPUT DATA
    # --------------------------------------------------

    def validate_input(self, input_data, model):

        try:
            logger.info("Validating prediction input")

            # Step 1: Accept DataFrame or dictionary

            if isinstance(input_data, dict):

                input_df = pd.DataFrame([input_data])

            elif isinstance(input_data, pd.DataFrame):

                input_df = input_data.copy()

            else:

                raise TypeError(
                    "Input must be a pandas DataFrame or dictionary"
                )

            if input_df.empty:
                raise ValueError(
                    "Prediction input cannot be empty"
                )

            if input_df.columns.duplicated().any():
                raise ValueError(
                    "Prediction input contains duplicate columns"
                )

            # Step 2: Preserve customer ID if supplied

            customer_ids = None

            if self.config.id_column in input_df.columns:

                customer_ids = input_df[
                    self.config.id_column
                ].reset_index(drop=True)

                input_df = input_df.drop(
                    columns=[self.config.id_column]
                )

            # Step 3: Reject target column

            if self.config.target_column in input_df.columns:

                raise ValueError(
                    f"Prediction input must not contain target column: "
                    f"{self.config.target_column}"
                )

            # Step 4: Validate original raw input columns

            expected_raw_columns = list(
                self.config.expected_raw_columns
            )

            missing_columns = [
                column
                for column in expected_raw_columns
                if column not in input_df.columns
            ]

            unexpected_columns = [
                column
                for column in input_df.columns
                if column not in expected_raw_columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns: {missing_columns}"
                )

            if unexpected_columns:
                raise ValueError(
                    f"Unexpected columns: {unexpected_columns}"
                )

            # Step 5: Arrange raw columns in training order

            input_df = input_df[expected_raw_columns]

            # Step 6: Clean raw input data

            input_df = self.preprocessing.clean_data(
                input_df
            )

            # Step 7: Apply the same feature engineering
            # used during model training

            input_df = (
                self.feature_engineering
                .initiate_feature_engineering(input_df)
            )

            # Step 8: Identify expected engineered features

            expected_model_features = list(
                model.named_steps[
                    "preprocessor"
                ].feature_names_in_
            )

            missing_features = [
                column
                for column in expected_model_features
                if column not in input_df.columns
            ]

            unexpected_features = [
                column
                for column in input_df.columns
                if column not in expected_model_features
            ]

            if missing_features or unexpected_features:

                raise ValueError(
                    "Engineered feature mismatch. "
                    f"Missing: {missing_features}; "
                    f"Unexpected: {unexpected_features}"
                )

            # Step 9: Arrange features in training order

            input_df = input_df[
                expected_model_features
            ]

            logger.info(
                "Prediction input validated successfully: %s",
                input_df.shape
            )

            return input_df, customer_ids

        except Exception as e:

            logger.exception("Input validation failed")

            raise ProjectException(
                "Unable to validate prediction input",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.3 GENERATE PREDICTIONS
    # --------------------------------------------------

    def predict(self, input_data, model=None):

        try:
            logger.info("Starting customer churn prediction")

            # Step 1: Load model if not supplied

            if model is None:
                model = self.load_model()

            # Step 2: Validate and prepare input

            X_input, customer_ids = self.validate_input(
                input_data,
                model
            )

            # Step 3: Get the classifier

            classifier = model.named_steps["classifier"]

            if not hasattr(classifier, "classes_"):
                raise ValueError(
                    "Trained classifier does not expose classes_"
                )

            # Step 4: Identify positive and negative encoded classes
            # Training mapping: No -> 0, Yes -> 1

            positive_value = (
                1 if self.config.positive_class == "Yes" else 0
            )

            negative_value = (
                1 - positive_value
            )

            classes = list(classifier.classes_)

            if positive_value not in classes:
                raise ValueError(
                    "Positive class not found in trained classifier"
                )

            if negative_value not in classes:
                raise ValueError(
                    "Negative class not found in trained classifier"
                )

            # Step 5: Get positive-class probability

            probabilities = model.predict_proba(X_input)

            positive_index = classes.index(positive_value)

            positive_probabilities = probabilities[
                :, positive_index
            ]

            # Step 6: Apply configured classification threshold

            threshold = self.config.classification_threshold

            if not 0 <= threshold <= 1:
                raise ValueError(
                    "Classification threshold must be between 0 and 1"
                )

            predicted_values = np.where(
                positive_probabilities >= threshold,
                positive_value,
                negative_value
            )

            # Step 7: Convert encoded predictions into readable labels

            prediction_labels = [
                self.config.positive_class
                if prediction == positive_value
                else self.config.negative_class
                for prediction in predicted_values
            ]

            # Step 8: Build prediction results

            results = pd.DataFrame({

                "predicted_churn": prediction_labels,

                "churn_probability": positive_probabilities,

                "churn_probability_percent": (
                    positive_probabilities * 100
                ).round(2)

            })

            # Step 9: Preserve customer IDs if supplied

            if customer_ids is not None:

                results.insert(
                    0,
                    self.config.id_column,
                    customer_ids
                )

            logger.info(
                "Predictions generated successfully for %s customers",
                len(results)
            )

            return results

        except Exception as e:

            logger.exception("Prediction failed")

            raise ProjectException(
                "Unable to generate customer predictions",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.4 COMPLETE PREDICTION PIPELINE
    # --------------------------------------------------

    def initiate_prediction(self, input_data):

        try:
            logger.info(
                "Initiating complete prediction pipeline"
            )

            # Step 1: Load trained model

            model = self.load_model()

            # Step 2: Generate predictions

            results = self.predict(
                input_data=input_data,
                model=model
            )

            logger.info(
                "Complete prediction pipeline finished successfully"
            )

            return results

        except Exception as e:

            logger.exception(
                "Complete prediction pipeline failed"
            )

            raise ProjectException(
                "Unable to complete prediction pipeline",
                original_error=e
            ) from e
