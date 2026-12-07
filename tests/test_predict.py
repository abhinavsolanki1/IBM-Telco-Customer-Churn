
import pandas as pd

from pathlib import Path

from src.models.predict import ModelPrediction


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_customer_prediction():

    # Step 1: Load sample customer records
    test_df = pd.read_csv(
        PROJECT_ROOT / "data" / "interim" / "test.csv"
    )

    # Step 2: Select five customers
    sample_customers = test_df.head(5).copy()

    # Step 3: Remove actual target
    # The model must predict without knowing the answer
    input_data = sample_customers.drop(
        columns=["Churn"]
    )

    # Step 4: Initialize prediction component
    predictor = ModelPrediction()

    # Step 5: Generate predictions
    results = predictor.initiate_prediction(
        input_data
    )

    # Step 6: Display results
    print("\n========== CUSTOMER CHURN PREDICTIONS ==========")

    print(results.to_string(index=False))

    # Step 7: Basic checks
    assert len(results) == 5

    assert "predicted_churn" in results.columns

    assert "churn_probability" in results.columns

    assert results["predicted_churn"].isin(
        ["Yes", "No"]
    ).all()

    assert results["churn_probability"].between(
        0, 1
    ).all()

    print("\nPrediction test passed successfully!")


if __name__ == "__main__":
    test_customer_prediction()
