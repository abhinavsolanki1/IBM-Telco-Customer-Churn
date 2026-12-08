
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from src.models.predict import ModelPrediction
from src.utils.common import read_yaml
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = read_yaml()


# ==================================================
# 1. PREDICTION PIPELINE CONFIGURATION
# ==================================================

@dataclass
class PredictionPipelineConfig:

    input_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["prediction_input_path"]
    )

    output_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["prediction_output_path"]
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
                    "Prediction input dataset is empty"
                )

            logger.info(
                "Input data loaded successfully: %s",
                input_df.shape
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

            if not isinstance(input_df, pd.DataFrame):

                raise TypeError(
                    "Prediction input must be a pandas DataFrame"
                )

            if input_df.empty:

                raise ValueError(
                    "Prediction input cannot be empty"
                )

            results = self.predictor.initiate_prediction(
                input_data=input_df
            )

            logger.info(
                "Predictions generated successfully: %s customers",
                len(results)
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

            if not isinstance(results, pd.DataFrame):

                raise TypeError(
                    "Prediction results must be a pandas DataFrame"
                )

            if results.empty:

                raise ValueError(
                    "Prediction results cannot be empty"
                )

            output_path = Path(
                self.config.output_path
            )

            if not output_path.is_absolute():

                output_path = PROJECT_ROOT / output_path

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            results.to_csv(
                output_path,
                index=False
            )

            logger.info(
                "Predictions saved successfully: %s",
                output_path
            )

            return output_path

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
            logger.info("=" * 60)
            logger.info("STARTING CUSTOMER PREDICTION PIPELINE")
            logger.info("=" * 60)

            # Stage 1: Load input data

            logger.info("STAGE 1/3: INPUT DATA LOADING")

            input_df = self.load_input_data()

            # Stage 2: Generate predictions

            logger.info("STAGE 2/3: CUSTOMER PREDICTION")

            results = self.generate_predictions(
                input_df
            )

            # Stage 3: Save predictions

            logger.info("STAGE 3/3: SAVE PREDICTIONS")

            output_path = self.save_predictions(
                results
            )

            logger.info("=" * 60)
            logger.info("PREDICTION PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 60)

            return {
                "results": results,
                "output_path": output_path
            }

        except Exception as e:

            logger.exception(
                "Complete prediction pipeline failed"
            )

            raise ProjectException(
                "Unable to execute prediction pipeline",
                original_error=e
            ) from e


# ==================================================
# 3. PIPELINE EXECUTION
# ==================================================

if __name__ == "__main__":

    pipeline = PredictionPipeline()

    output = pipeline.run()

    results = output["results"]

    print("\n" + "=" * 60)
    print("       IBM TELCO CUSTOMER CHURN PREDICTIONS")
    print("=" * 60)

    print("\nPrediction preview:")
    print(results.head(10).to_string(index=False))

    total_customers = len(results)

    churn_count = (
        results["predicted_churn"] == "Yes"
    ).sum()

    retention_count = (
        results["predicted_churn"] == "No"
    ).sum()

    churn_rate = (
        churn_count / total_customers * 100
    )

    print("\nPREDICTION SUMMARY")
    print("-" * 60)

    print(f"Total customers: {total_customers}")
    print(f"Predicted churn: {churn_count}")
    print(f"Predicted retention: {retention_count}")
    print(f"Predicted churn rate: {churn_rate:.2f}%")

    print("\nOutput saved to:")
    print(output["output_path"])

    print("\n" + "=" * 60)
    print("             PIPELINE FINISHED")
    print("=" * 60)
