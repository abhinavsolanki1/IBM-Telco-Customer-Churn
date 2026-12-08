
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from src.data.ingestion import DataIngestion
from src.data.validation import DataValidation
from src.models.train import ModelTraining
from src.models.evaluate import ModelEvaluation

from src.utils.common import read_yaml
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG = read_yaml()


# ==================================================
# 1. TRAINING PIPELINE CONFIGURATION
# ==================================================

@dataclass
class TrainingPipelineConfig:

    train_data_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["train_data_path"]
    )

    test_data_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["test_data_path"]
    )


# ==================================================
# 2. TRAINING PIPELINE
# ==================================================

class TrainingPipeline:

    def __init__(self, config: TrainingPipelineConfig = None):

        self.config = config or TrainingPipelineConfig()

        self.ingestion = DataIngestion()
        self.validation = DataValidation()
        self.trainer = ModelTraining()
        self.evaluator = ModelEvaluation()

        logger.info("TrainingPipeline initialized")

    # --------------------------------------------------
    # 2.1 DATA INGESTION
    # --------------------------------------------------

    def run_data_ingestion(self):

        try:
            logger.info("Running data ingestion stage")

            train_path, test_path = (
                self.ingestion.initiate_data_ingestion()
            )

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logger.info(
                "Training dataset loaded: %s",
                train_df.shape
            )

            logger.info(
                "Testing dataset loaded: %s",
                test_df.shape
            )

            return train_df, test_df

        except Exception as e:

            logger.exception("Data ingestion stage failed")

            raise ProjectException(
                "Training pipeline: data ingestion failed",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.2 DATA VALIDATION
    # --------------------------------------------------

    def run_data_validation(self, train_df, test_df):

        try:
            logger.info("Running data validation stage")

            validation_report = (
                self.validation.initiate_data_validation(
                    train_df,
                    test_df
                )
            )

            logger.info(
                "Data validation completed successfully"
            )

            return validation_report

        except Exception as e:

            logger.exception("Data validation stage failed")

            raise ProjectException(
                "Training pipeline: data validation failed",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.3 MODEL TRAINING
    # --------------------------------------------------

    def run_model_training(self, train_df):

        try:
            logger.info("Running candidate model training")

            model_results = self.trainer.train_models(
                train_df
            )

            logger.info(
                "Candidate model evaluation completed: %s models",
                len(model_results)
            )

            return model_results

        except Exception as e:

            logger.exception("Model training stage failed")

            raise ProjectException(
                "Training pipeline: model training failed",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.4 BEST MODEL SELECTION
    # --------------------------------------------------

    def run_model_selection(self, train_df, model_results):

        try:
            logger.info("Running best model selection stage")

            best_model_name, best_model = (
                self.trainer.select_best_model(
                    train_df,
                    model_results
                )
            )

            logger.info(
                "Best model selected successfully: %s",
                best_model_name
            )

            return best_model_name, best_model

        except Exception as e:

            logger.exception("Model selection stage failed")

            raise ProjectException(
                "Training pipeline: model selection failed",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.5 MODEL EVALUATION
    # --------------------------------------------------

    def run_model_evaluation(self):

        try:
            logger.info("Running final model evaluation")

            evaluation_results = (
                self.evaluator.initiate_model_evaluation()
            )

            logger.info(
                "Final model evaluation completed successfully"
            )

            return evaluation_results

        except Exception as e:

            logger.exception("Model evaluation stage failed")

            raise ProjectException(
                "Training pipeline: model evaluation failed",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.6 COMPLETE TRAINING PIPELINE
    # --------------------------------------------------

    def run(self):

        try:
            logger.info("=" * 65)
            logger.info("STARTING COMPLETE TRAINING PIPELINE")
            logger.info("=" * 65)

            # Stage 1: Data ingestion

            logger.info("STAGE 1/5: DATA INGESTION")

            train_df, test_df = (
                self.run_data_ingestion()
            )

            # Stage 2: Data validation

            logger.info("STAGE 2/5: DATA VALIDATION")

            validation_report = (
                self.run_data_validation(
                    train_df,
                    test_df
                )
            )

            # Stage 3: Candidate model training

            logger.info("STAGE 3/5: MODEL TRAINING")

            model_results = (
                self.run_model_training(
                    train_df
                )
            )

            # Stage 4: Best model selection

            logger.info("STAGE 4/5: MODEL SELECTION")

            best_model_name, best_model = (
                self.run_model_selection(
                    train_df,
                    model_results
                )
            )

            # Stage 5: Final model evaluation

            logger.info("STAGE 5/5: MODEL EVALUATION")

            evaluation_results = (
                self.run_model_evaluation()
            )

            logger.info("=" * 65)
            logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 65)

            return {

                "validation_report": validation_report,

                "model_results": model_results,

                "best_model_name": best_model_name,

                "best_model": best_model,

                "evaluation_results": evaluation_results

            }

        except Exception as e:

            logger.exception(
                "Complete training pipeline failed"
            )

            raise ProjectException(
                "Unable to execute complete training pipeline",
                original_error=e
            ) from e


# ==================================================
# 3. PIPELINE EXECUTION
# ==================================================

if __name__ == "__main__":

    pipeline = TrainingPipeline()

    results = pipeline.run()

    print("\n" + "=" * 65)
    print("          IBM TELCO CUSTOMER CHURN")
    print("             TRAINING RESULTS")
    print("=" * 65)

    # Best model

    print(
        f"\nBest Model: {results['best_model_name']}"
    )

    # Cross-validation results

    print("\nCROSS-VALIDATION RESULTS")
    print("-" * 65)

    for model_name, metrics in results["model_results"].items():

        if "mean_f1" in metrics:

            f1_score = metrics["mean_f1"]
            roc_auc = metrics.get("mean_roc_auc")

            if roc_auc is not None:

                print(
                    f"{model_name:<25} "
                    f"F1: {f1_score:.4f} | "
                    f"ROC-AUC: {roc_auc:.4f}"
                )

            else:

                print(
                    f"{model_name:<25} "
                    f"F1: {f1_score:.4f}"
                )

    # Final test evaluation

    print("\nFINAL TEST EVALUATION")
    print("-" * 65)

    for metric, value in results["evaluation_results"].items():

        if isinstance(value, (int, float)):

            print(
                f"{metric:<30}: {value:.4f}"
            )

    print("\n" + "=" * 65)
    print("             PIPELINE FINISHED")
    print("=" * 65)
