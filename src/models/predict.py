
import pandas as pd
import joblib

from pathlib import Path
from dataclasses import dataclass

from src.features.preprocessing import DataPreprocessing
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==================================================
# 1. MODEL PREDICTION CONFIGURATION
# ==================================================

@dataclass
class ModelPredictionConfig:

    model_path: Path = (
        PROJECT_ROOT / "artifacts" / "best_model.pkl"
    )


# ==================================================
# 2. MODEL PREDICTION COMPONENT
# ==================================================

class ModelPrediction:

    def __init__(self, config: ModelPredictionConfig = None):

        self.config = config or ModelPredictionConfig()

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

            model = joblib.load(
                self.config.model_path
            )

            logger.info(
                f"Model loaded successfully: {self.config.model_path}"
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

            # Step 2: Preserve customer ID if supplied
            customer_ids = None

            if "customerID" in input_df.columns:

                customer_ids = input_df["customerID"].copy()

                input_df = input_df.drop(
                    columns=["customerID"]
                )

            # Step 3: Identify expected model features
            expected_columns = list(
                model.named_steps["preprocessor"].feature_names_in_
            )

            # Step 4: Check missing and unexpected columns
            missing_columns = [
                column
                for column in expected_columns
                if column not in input_df.columns
            ]

            unexpected_columns = [
                column
                for column in input_df.columns
                if column not in expected_columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns: {missing_columns}"
                )

            if unexpected_columns:
                raise ValueError(
                    f"Unexpected columns: {unexpected_columns}"
                )

            # Step 5: Arrange columns in training order
            input_df = input_df[expected_columns]

            # Step 6: Clean input data
            preprocessing = DataPreprocessing()

            input_df = preprocessing.clean_data(input_df)

            logger.info(
                f"Prediction input validated: {input_df.shape}"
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

            # Step 3: Predict class labels
            predictions = model.predict(X_input)

            # Step 4: Predict churn probabilities
            probabilities = model.predict_proba(X_input)[:, 1]

            # Step 5: Convert predictions into readable labels
            prediction_labels = [
                "Yes" if prediction == 1 else "No"
                for prediction in predictions
            ]

            # Step 6: Build prediction results
            results = pd.DataFrame({

                "predicted_churn": prediction_labels,

                "churn_probability": probabilities,

                "churn_probability_percent": (
                    probabilities * 100
                ).round(2)
            })

            # Step 7: Preserve customer IDs if supplied
            if customer_ids is not None:

                results.insert(
                    0,
                    "customerID",
                    customer_ids.reset_index(drop=True)
                )

            logger.info(
                f"Predictions generated successfully: "
                f"{len(results)} customers"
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
