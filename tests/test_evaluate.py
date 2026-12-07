
from src.models.evaluate import ModelEvaluation


def test_model_evaluation():

    evaluator = ModelEvaluation()

    results = evaluator.initiate_model_evaluation()

    metrics = results["metrics"]

    print("\n========== FINAL MODEL EVALUATION ==========")

    print("\nClassification Metrics:")

    for metric, value in metrics.items():

        if metric not in [
            "confusion_matrix",
            "classification_report"
        ]:
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print("\nClassification Report:")
    print(metrics["classification_report"])

    print("\nGenerated Files:")

    print(f"Report: {results['report_path']}")
    print(f"Confusion Matrix: {results['confusion_matrix_path']}")
    print(f"ROC Curve: {results['roc_curve_path']}")
    print(
        f"Precision-Recall Curve: "
        f"{results['precision_recall_curve_path']}"
    )


if __name__ == "__main__":
    test_model_evaluation()


