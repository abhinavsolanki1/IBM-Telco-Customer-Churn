
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from src.models.predict import ModelPrediction
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==================================================
# 1. PREDICTION PIPELINE CONFIGURATION
# ==================================================

@dataclass
class PredictionPipelineConfig:

    input_path: Path = (
        PROJECT_ROOT / "data" / "prediction" / "new_customers.csv"
    )

    output_path: Path = (
        PROJECT_ROOT / "reports" / "customer_predictions.csv"
    )


# ==================================================
# 2. PREDICTION PIPELINE
# ==================================================

class PredictionPipeline:

    def __init__(self, config: PredictionPipelineConfig = None):

        self.config = config or PredictionPipelineConfig()

        self.predictor = ModelPrediction()

        logger.info("PredictionPipeline initialized")

    # --------------------------------------------------
    # 2.1 LOAD INPUT DATA
    # --------------------------------------------------

    def load_input_data(self):

        try:
            logger.info("Loading new customer data")

            if not self.config.input_path.exists():
                raise FileNotFoundError(
                    f"Input dataset not found: {self.config.input_path}"
                )

            input_df = pd.read_csv(
                self.config.input_path
            )

            if input_df.empty:
                raise ValueError(
                    "Input dataset is empty"
                )

            logger.info(
                f"Input data loaded successfully: {input_df.shape}"
            )

            return input_df

        except Exception as e:

            logger.exception("Input data loading failed")

            raise ProjectException(
                "Unable to load prediction input data",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.2 GENERATE CUSTOMER PREDICTIONS
    # --------------------------------------------------

    def generate_predictions(self, input_df):

        try:
            logger.info("Generating customer predictions")

            results = self.predictor.initiate_prediction(
                input_df
            )

            logger.info(
                f"Predictions generated successfully: {len(results)}"
            )

            return results

        except Exception as e:

            logger.exception("Prediction generation failed")

            raise ProjectException(
                "Unable to generate predictions",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.3 SAVE PREDICTION RESULTS
    # --------------------------------------------------

    def save_predictions(self, results):

        try:
            logger.info("Saving customer predictions")

            self.config.output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            results.to_csv(
                self.config.output_path,
                index=False
            )

            logger.info(
                f"Predictions saved successfully: "
                f"{self.config.output_path}"
            )

            return self.config.output_path

        except Exception as e:

            logger.exception("Saving predictions failed")

            raise ProjectException(
                "Unable to save prediction results",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.4 COMPLETE PREDICTION PIPELINE
    # --------------------------------------------------

    def run(self):

        try:
            logger.info(
                "Starting complete prediction pipeline"
            )

            # Step 1: Load input data
            input_df = self.load_input_data()

            # Step 2: Generate predictions
            results = self.generate_predictions(
                input_df
            )

            # Step 3: Save predictions
            output_path = self.save_predictions(
                results
            )

            logger.info(
                "Prediction pipeline completed successfully"
            )

            return {
                "results": results,
                "output_path": output_path
            }

        except Exception as e:

            logger.exception(
                "Prediction pipeline failed"
            )

            raise ProjectException(
                "Unable to execute prediction pipeline",
                original_error=e
            ) from e
