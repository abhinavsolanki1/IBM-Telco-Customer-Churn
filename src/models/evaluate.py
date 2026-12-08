
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from dataclasses import dataclass

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from src.features.preprocessing import DataPreprocessing
from src.features.build_features import FeatureEngineering

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException
from src.utils.common import read_yaml


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG = read_yaml()


# ============================================================
# 1. MODEL EVALUATION CONFIGURATION
# ============================================================

@dataclass
class ModelEvaluationConfig:

    model_path: Path = (
        PROJECT_ROOT / CONFIG["training"]["best_model_path"]
    )

    test_data_path: Path = (
        PROJECT_ROOT / CONFIG["data"]["test_data_path"]
    )

    report_path: Path = (
        PROJECT_ROOT / CONFIG["evaluation"]["report_path"]
    )

    report_filename: str = (
        CONFIG["evaluation"]["report_filename"]
    )

    confusion_matrix_filename: str = (
        CONFIG["evaluation"]["confusion_matrix_filename"]
    )

    roc_curve_filename: str = (
        CONFIG["evaluation"]["roc_curve_filename"]
    )

    precision_recall_curve_filename: str = (
        CONFIG["evaluation"]["precision_recall_curve_filename"]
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

    metrics: tuple = tuple(
        CONFIG["evaluation"]["metrics"]
    )


# ============================================================
# 2. MODEL EVALUATION COMPONENT
# ============================================================

class ModelEvaluation:

    def __init__(self, config: ModelEvaluationConfig = None):

        self.config = config or ModelEvaluationConfig()

        self.preprocessing = DataPreprocessing()

        self.feature_engineering = FeatureEngineering()

        self.y_test = None
        self.y_pred = None
        self.y_prob = None

        self.model_name = None

        logger.info("ModelEvaluation initialized")

    # --------------------------------------------------------
    # 2.1 LOAD TRAINED MODEL
    # --------------------------------------------------------

    def load_model(self):

        try:
            logger.info("Loading trained model")

            if not self.config.model_path.exists():
                raise FileNotFoundError(
                    f"Model not found: {self.config.model_path}"
                )

            model = joblib.load(
                self.config.model_path
            )

            if not hasattr(model, "named_steps"):
                raise TypeError(
                    "Saved model must be a sklearn Pipeline"
                )

            if "preprocessor" not in model.named_steps:
                raise ValueError(
                    "Model pipeline is missing its preprocessor"
                )

            if "classifier" not in model.named_steps:
                raise ValueError(
                    "Model pipeline is missing its classifier"
                )

            classifier = model.named_steps["classifier"]

            if not hasattr(classifier, "predict_proba"):
                raise ValueError(
                    "Selected classifier does not support predict_proba"
                )

            self.model_name = classifier.__class__.__name__

            logger.info(
                f"Model loaded successfully: {self.model_name}"
            )

            return model

        except Exception as e:

            logger.exception("Model loading failed")

            raise ProjectException(
                "Unable to load trained model",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.2 LOAD AND PREPARE TEST DATA
    # --------------------------------------------------------

    def load_test_data(self):

        try:
            logger.info("Loading test dataset")

            if not self.config.test_data_path.exists():
                raise FileNotFoundError(
                    f"Test dataset not found: "
                    f"{self.config.test_data_path}"
                )

            test_df = pd.read_csv(
                self.config.test_data_path
            )

            if test_df.empty:
                raise ValueError(
                    "Test dataset is empty"
                )

            logger.info(
                f"Test dataset loaded: {test_df.shape}"
            )

            # Step 1: Clean raw test data.
            test_df = self.preprocessing.clean_data(
                test_df
            )

            # Step 2: Apply the same feature engineering
            # used during model training.
            test_df = (
                self.feature_engineering.initiate_feature_engineering(
                    test_df
                )
            )

            # Step 3: Separate features and target.
            X_test, y_test = (
                self.preprocessing.separate_features_target(
                    test_df
                )
            )

            # Step 4: Encode target labels.
            target_mapping = {
                self.config.negative_class: 0,
                self.config.positive_class: 1
            }

            y_test = y_test.map(target_mapping)

            if y_test.isnull().any():
                raise ValueError(
                    "Test target contains unexpected values"
                )

            if y_test.nunique() != 2:
                raise ValueError(
                    "Test dataset must contain both target classes"
                )

            logger.info(
                f"Test feature shape: {X_test.shape}"
            )

            logger.info(
                f"Test target shape: {y_test.shape}"
            )

            return X_test, y_test

        except Exception as e:

            logger.exception("Test data loading failed")

            raise ProjectException(
                "Unable to load and prepare test data",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.3 EVALUATE MODEL ON UNSEEN TEST DATA
    # --------------------------------------------------------

    def evaluate_model(self, model, X_test, y_test):

        try:
            logger.info("Starting model evaluation")

            threshold = self.config.classification_threshold

            if not 0 < threshold < 1:
                raise ValueError(
                    "Classification threshold must be between 0 and 1"
                )

            # Step 1: Generate probability estimates.
            probabilities = model.predict_proba(X_test)

            # Step 2: Identify the positive class probability.
            classifier = model.named_steps["classifier"]

            classes = list(classifier.classes_)

            if 1 not in classes:
                raise ValueError(
                    "Positive class label 1 is not available in model"
                )

            positive_class_index = classes.index(1)

            y_prob = probabilities[:, positive_class_index]

            # Step 3: Apply configured classification threshold.
            y_pred = (
                y_prob >= threshold
            ).astype(int)

            # Step 4: Calculate evaluation metrics.
            available_metrics = {

                "accuracy": float(
                    accuracy_score(y_test, y_pred)
                ),

                "precision": float(
                    precision_score(
                        y_test,
                        y_pred,
                        zero_division=0
                    )
                ),

                "recall": float(
                    recall_score(
                        y_test,
                        y_pred,
                        zero_division=0
                    )
                ),

                "f1": float(
                    f1_score(
                        y_test,
                        y_pred,
                        zero_division=0
                    )
                ),

                "roc_auc": float(
                    roc_auc_score(y_test, y_prob)
                ),

                "average_precision": float(
                    average_precision_score(y_test, y_prob)
                )
            }

            # Step 5: Keep configured metrics in the report.
            unsupported_metrics = [
                metric
                for metric in self.config.metrics
                if metric not in available_metrics
            ]

            if unsupported_metrics:
                raise ValueError(
                    f"Unsupported evaluation metrics: "
                    f"{unsupported_metrics}"
                )

            metrics = {
                metric: available_metrics[metric]
                for metric in self.config.metrics
            }

            # Step 6: Generate confusion matrix.
            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=[0, 1]
            )

            metrics["confusion_matrix"] = cm.tolist()

            # Step 7: Generate classification report.
            report = classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=[
                    self.config.negative_class,
                    self.config.positive_class
                ],
                output_dict=True,
                zero_division=0
            )

            metrics["classification_report"] = report

            # Step 8: Save evaluation metadata.
            metrics["model_name"] = self.model_name
            metrics["classification_threshold"] = threshold

            # Step 9: Store values for visualization.
            self.y_test = y_test
            self.y_pred = y_pred
            self.y_prob = y_prob

            logger.info("Model evaluation completed")

            for metric_name, metric_value in available_metrics.items():

                if metric_name in self.config.metrics:
                    logger.info(
                        f"{metric_name}: {metric_value:.4f}"
                    )

            logger.info(
                f"Classification threshold: {threshold}"
            )

            logger.info(
                f"Confusion matrix:\n{cm}"
            )

            return metrics

        except Exception as e:

            logger.exception("Model evaluation failed")

            raise ProjectException(
                "Unable to evaluate trained model",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.4 PLOT CONFUSION MATRIX
    # --------------------------------------------------------

    def plot_confusion_matrix(self, metrics):

        try:
            logger.info("Generating confusion matrix plot")

            cm = metrics["confusion_matrix"]

            fig, ax = plt.subplots(figsize=(7, 5))

            image = ax.imshow(
                cm,
                interpolation="nearest",
                cmap="Blues"
            )

            fig.colorbar(image, ax=ax)

            classes = [
                self.config.negative_class,
                self.config.positive_class
            ]

            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=classes,
                yticklabels=classes,
                xlabel="Predicted Label",
                ylabel="Actual Label",
                title="Confusion Matrix"
            )

            threshold = max(max(row) for row in cm) / 2

            for i in range(2):

                for j in range(2):

                    ax.text(
                        j,
                        i,
                        str(cm[i][j]),
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if cm[i][j] > threshold
                            else "black"
                        ),
                        fontsize=13
                    )

            fig.tight_layout()

            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            plot_path = (
                self.config.report_path
                / self.config.confusion_matrix_filename
            )

            fig.savefig(
                plot_path,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

            logger.info(
                f"Confusion matrix saved: {plot_path}"
            )

            return plot_path

        except Exception as e:

            logger.exception(
                "Confusion matrix plotting failed"
            )

            raise ProjectException(
                "Unable to generate confusion matrix",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.5 PLOT ROC CURVE
    # --------------------------------------------------------

    def plot_roc_curve(self, metrics):

        try:
            logger.info("Generating ROC curve")

            fpr, tpr, _ = roc_curve(
                self.y_test,
                self.y_prob
            )

            auc_score = metrics["roc_auc"]

            fig, ax = plt.subplots(figsize=(7, 5))

            ax.plot(
                fpr,
                tpr,
                label=(
                    f"{self.model_name} "
                    f"(AUC = {auc_score:.3f})"
                )
            )

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                label="Random Classifier"
            )

            ax.set(
                xlabel="False Positive Rate",
                ylabel="True Positive Rate",
                title="Receiver Operating Characteristic Curve"
            )

            ax.legend(loc="lower right")
            ax.grid(alpha=0.3)

            fig.tight_layout()

            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            plot_path = (
                self.config.report_path
                / self.config.roc_curve_filename
            )

            fig.savefig(
                plot_path,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

            logger.info(
                f"ROC curve saved: {plot_path}"
            )

            return plot_path

        except Exception as e:

            logger.exception("ROC curve plotting failed")

            raise ProjectException(
                "Unable to generate ROC curve",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.6 PLOT PRECISION-RECALL CURVE
    # --------------------------------------------------------

    def plot_precision_recall_curve(self, metrics):

        try:
            logger.info(
                "Generating precision-recall curve"
            )

            precision, recall, _ = precision_recall_curve(
                self.y_test,
                self.y_prob
            )

            avg_precision = metrics["average_precision"]

            baseline = self.y_test.mean()

            fig, ax = plt.subplots(figsize=(7, 5))

            ax.plot(
                recall,
                precision,
                label=(
                    f"{self.model_name} "
                    f"(AP = {avg_precision:.3f})"
                )
            )

            ax.axhline(
                y=baseline,
                linestyle="--",
                label=f"Baseline = {baseline:.3f}"
            )

            ax.set(
                xlabel="Recall",
                ylabel="Precision",
                title="Precision-Recall Curve"
            )

            ax.legend(loc="best")
            ax.grid(alpha=0.3)

            fig.tight_layout()

            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            plot_path = (
                self.config.report_path
                / self.config.precision_recall_curve_filename
            )

            fig.savefig(
                plot_path,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

            logger.info(
                f"Precision-recall curve saved: {plot_path}"
            )

            return plot_path

        except Exception as e:

            logger.exception(
                "Precision-recall curve plotting failed"
            )

            raise ProjectException(
                "Unable to generate precision-recall curve",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.7 SAVE EVALUATION REPORT
    # --------------------------------------------------------

    def save_evaluation_report(self, metrics):

        try:
            logger.info("Saving evaluation report")

            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            report_file = (
                self.config.report_path
                / self.config.report_filename
            )

            with open(
                report_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    metrics,
                    file,
                    indent=4
                )

            logger.info(
                f"Evaluation report saved: {report_file}"
            )

            return report_file

        except Exception as e:

            logger.exception(
                "Saving evaluation report failed"
            )

            raise ProjectException(
                "Unable to save evaluation report",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.8 COMPLETE MODEL EVALUATION PIPELINE
    # --------------------------------------------------------

    def initiate_model_evaluation(self):

        try:
            logger.info(
                "Initiating complete model evaluation pipeline"
            )

            # Step 1: Load trained model.
            model = self.load_model()

            # Step 2: Load unseen test data.
            X_test, y_test = self.load_test_data()

            # Step 3: Evaluate model.
            metrics = self.evaluate_model(
                model,
                X_test,
                y_test
            )

            # Step 4: Generate visualizations.
            confusion_matrix_path = (
                self.plot_confusion_matrix(metrics)
            )

            roc_curve_path = (
                self.plot_roc_curve(metrics)
            )

            precision_recall_path = (
                self.plot_precision_recall_curve(metrics)
            )

            # Step 5: Save evaluation report.
            report_path = self.save_evaluation_report(
                metrics
            )

            logger.info(
                "Complete model evaluation pipeline finished"
            )

            return {
                "metrics": metrics,
                "report_path": str(report_path),
                "confusion_matrix_path": str(confusion_matrix_path),
                "roc_curve_path": str(roc_curve_path),
                "precision_recall_curve_path": str(
                    precision_recall_path
                )
            }

        except Exception as e:

            logger.exception(
                "Complete model evaluation pipeline failed"
            )

            raise ProjectException(
                "Unable to complete model evaluation pipeline",
                original_error=e
            ) from e
