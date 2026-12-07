
import json
import pandas as pd
import joblib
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
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==================================================
# 1. MODEL EVALUATION CONFIGURATION
# ==================================================

@dataclass
class ModelEvaluationConfig:

    model_path: Path = (
        PROJECT_ROOT / "artifacts" / "best_model.pkl"
    )

    test_data_path: Path = (
        PROJECT_ROOT / "data" / "interim" / "test.csv"
    )

    report_path: Path = (
        PROJECT_ROOT / "reports"
    )


# ==================================================
# 2. MODEL EVALUATION COMPONENT
# ==================================================

class ModelEvaluation:

    def __init__(self, config: ModelEvaluationConfig = None):

        self.config = config or ModelEvaluationConfig()

        logger.info("ModelEvaluation initialized")

    # --------------------------------------------------
    # 2.1 LOAD TRAINED MODEL
    # --------------------------------------------------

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

            logger.info(
                f"Model loaded successfully: {self.config.model_path}"
            )

            return model

        except Exception as e:

            logger.exception("Model loading failed")

            raise ProjectException(
                "Unable to load trained model",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.2 LOAD AND PREPARE TEST DATA
    # --------------------------------------------------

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

            logger.info(
                f"Test dataset loaded successfully: {test_df.shape}"
            )

            # Initialize preprocessing utility
            preprocessing = DataPreprocessing()

            # Clean test data
            test_df = preprocessing.clean_data(test_df)

            # Separate features and target
            X_test, y_test = (
                preprocessing.separate_features_target(test_df)
            )

            # Encode target
            y_test = y_test.map({
                "No": 0,
                "Yes": 1
            })

            if y_test.isnull().any():
                raise ValueError(
                    "Test target contains unexpected values"
                )

            logger.info(
                f"Test features shape: {X_test.shape}"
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

    # --------------------------------------------------
    # 2.3 EVALUATE MODEL ON UNSEEN TEST DATA
    # --------------------------------------------------

    def evaluate_model(self, model, X_test, y_test):

        try:
            logger.info("Starting model evaluation")

            # Step 1: Generate predicted classes
            y_pred = model.predict(X_test)

            # Step 2: Generate probability estimates
            y_prob = model.predict_proba(X_test)[:, 1]

            # Step 3: Calculate classification metrics
            metrics = {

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

            # Step 4: Generate confusion matrix
            cm = confusion_matrix(
                y_test,
                y_pred,
                labels=[0, 1]
            )

            metrics["confusion_matrix"] = cm.tolist()

            # Step 5: Generate detailed classification report
            report = classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["No Churn", "Churn"],
                output_dict=True,
                zero_division=0
            )

            metrics["classification_report"] = report

            # Step 6: Store predictions and probabilities
            self.y_test = y_test
            self.y_pred = y_pred
            self.y_prob = y_prob

            # Step 7: Log results
            logger.info("Model evaluation completed")

            for metric_name, metric_value in metrics.items():

                if metric_name in [
                    "confusion_matrix",
                    "classification_report"
                ]:
                    continue

                logger.info(
                    f"{metric_name}: {metric_value:.4f}"
                )

            logger.info(
                f"Confusion Matrix:\n{cm}"
            )

            return metrics

        except Exception as e:

            logger.exception("Model evaluation failed")

            raise ProjectException(
                "Unable to evaluate trained model",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.4 PLOT CONFUSION MATRIX
    # --------------------------------------------------

    def plot_confusion_matrix(self, metrics):

        try:
            logger.info("Generating confusion matrix plot")

            # Extract confusion matrix
            cm = metrics["confusion_matrix"]

            # Create figure and axis
            fig, ax = plt.subplots(figsize=(7, 5))

            # Display matrix
            image = ax.imshow(
                cm,
                interpolation="nearest",
                cmap="Blues"
            )

            # Add color bar
            fig.colorbar(image, ax=ax)

            # Configure axis labels
            classes = ["No Churn", "Churn"]

            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=classes,
                yticklabels=classes,
                xlabel="Predicted Label",
                ylabel="Actual Label",
                title="Confusion Matrix"
            )

            # Write values inside cells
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

            # Save figure
            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            plot_path = (
                self.config.report_path / "confusion_matrix.png"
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

    # --------------------------------------------------
    # 2.5 PLOT ROC CURVE
    # --------------------------------------------------

    def plot_roc_curve(self, metrics):

        try:
            logger.info("Generating ROC curve")

            # Calculate ROC coordinates
            fpr, tpr, thresholds = roc_curve(
                self.y_test,
                self.y_prob
            )

            # Extract AUC
            auc_score = metrics["roc_auc"]

            # Create plot
            fig, ax = plt.subplots(figsize=(7, 5))

            ax.plot(
                fpr,
                tpr,
                label=f"Logistic Regression (AUC = {auc_score:.3f})"
            )

            # Random classifier reference line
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

            # Save plot
            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            plot_path = (
                self.config.report_path / "roc_curve.png"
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

    # --------------------------------------------------
    # 2.6 PLOT PRECISION-RECALL CURVE
    # --------------------------------------------------

    def plot_precision_recall_curve(self, metrics):

        try:
            logger.info(
                "Generating precision-recall curve"
            )

            # Calculate precision and recall values
            precision, recall, thresholds = (
                precision_recall_curve(
                    self.y_test,
                    self.y_prob
                )
            )

            # Extract average precision
            avg_precision = metrics["average_precision"]

            # Calculate positive class baseline
            baseline = self.y_test.mean()

            # Create plot
            fig, ax = plt.subplots(figsize=(7, 5))

            ax.plot(
                recall,
                precision,
                label=f"Model (AP = {avg_precision:.3f})"
            )

            # Baseline reference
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

            # Save plot
            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            plot_path = (
                self.config.report_path / "precision_recall_curve.png"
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

    # --------------------------------------------------
    # 2.7 SAVE EVALUATION REPORT
    # --------------------------------------------------

    def save_evaluation_report(self, metrics):

        try:
            logger.info("Saving evaluation report")

            # Create reports directory
            self.config.report_path.mkdir(
                parents=True,
                exist_ok=True
            )

            report_file = (
                self.config.report_path / "evaluation_report.json"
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

    # --------------------------------------------------
    # 2.8 COMPLETE MODEL EVALUATION PIPELINE
    # --------------------------------------------------

    def initiate_model_evaluation(self):

        try:
            logger.info(
                "Initiating complete model evaluation pipeline"
            )

            # Step 1: Load trained model
            model = self.load_model()

            # Step 2: Load unseen test data
            X_test, y_test = self.load_test_data()

            # Step 3: Evaluate model
            metrics = self.evaluate_model(
                model,
                X_test,
                y_test
            )

            # Step 4: Generate visualizations
            confusion_matrix_path = (
                self.plot_confusion_matrix(metrics)
            )

            roc_curve_path = (
                self.plot_roc_curve(metrics)
            )

            precision_recall_path = (
                self.plot_precision_recall_curve(metrics)
            )

            # Step 5: Save evaluation report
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
