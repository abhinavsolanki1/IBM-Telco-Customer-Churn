
import pandas as pd

from pathlib import Path
from dataclasses import dataclass

from src.data.ingestion import DataIngestion
from src.data.validation import DataValidation
from src.models.train import ModelTraining
from src.models.evaluate import ModelEvaluation

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==================================================
# 1. TRAINING PIPELINE CONFIGURATION
# ==================================================

@dataclass
class TrainingPipelineConfig:

    train_data_path: Path = (
        PROJECT_ROOT / "data" / "interim" / "train.csv"
    )

    test_data_path: Path = (
        PROJECT_ROOT / "data" / "interim" / "test.csv"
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
            logger.info("Running data ingestion")

            train_path, test_path = (
                self.ingestion.initiate_data_ingestion()
            )

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logger.info(
                f"Training dataset loaded: {train_df.shape}"
            )

            logger.info(
                f"Testing dataset loaded: {test_df.shape}"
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
            logger.info("Running data validation")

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

            results = self.trainer.train_models(train_df)

            logger.info(
                f"Candidate models evaluated: {len(results)}"
            )

            return results

        except Exception as e:

            logger.exception("Model training stage failed")

            raise ProjectException(
                "Training pipeline: model training failed",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.4 BEST MODEL SELECTION
    # --------------------------------------------------

    def run_model_selection(self, train_df, results):

        try:
            logger.info("Selecting and saving best model")

            best_model_name, best_model = (
                self.trainer.select_best_model(
                    train_df,
                    results
                )
            )

            logger.info(
                f"Selected model: {best_model_name}"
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
            logger.info("=" * 60)
            logger.info("STARTING COMPLETE TRAINING PIPELINE")
            logger.info("=" * 60)

            # Stage 1: Data ingestion
            train_df, test_df = self.run_data_ingestion()

            # Stage 2: Data validation
            validation_report = self.run_data_validation(
                train_df,
                test_df
            )

            # Stage 3: Train candidate models
            model_results = self.run_model_training(
                train_df
            )

            # Stage 4: Select and save best model
            best_model_name, best_model = (
                self.run_model_selection(
                    train_df,
                    model_results
                )
            )

            # Stage 5: Evaluate selected model
            evaluation_results = self.run_model_evaluation()

            logger.info("=" * 60)
            logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 60)

            return {
                "validation_report": validation_report,
                "model_results": model_results,
                "best_model_name": best_model_name,
                "best_model": best_model,
                "evaluation_results": evaluation_results
            }

        except Exception as e:

            logger.exception("Complete training pipeline failed")

            raise ProjectException(
                "Unable to execute complete training pipeline",
                original_error=e
            ) from e


if __name__ == "__main__":

    pipeline = TrainingPipeline()

    results = pipeline.run()

    print("\n========== TRAINING PIPELINE RESULTS ==========")

    print(
        f"\nBest Model: {results['best_model_name']}"
    )

    print("\nCross-validation results:")

    for model_name, metrics in results["model_results"].items():

        if "mean_f1" in metrics:

            print(
                f"{model_name}: "
                f"F1 = {metrics['mean_f1']:.4f}, "
                f"ROC-AUC = {metrics['mean_roc_auc']:.4f}"
            )

    print("\nFinal Test Evaluation:")

    for metric, value in results["evaluation_results"].items():

        if isinstance(value, (int, float)):

            print(f"{metric}: {value:.4f}")
