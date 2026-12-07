
import pandas as pd

from pathlib import Path

from src.pipelines.predict_pipeline import (
    PredictionPipeline,
    PredictionPipelineConfig
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_prediction_pipeline():

    # Step 1: Prepare sample customer input
    test_df = pd.read_csv(
        PROJECT_ROOT / "data" / "interim" / "test.csv"
    )

    sample_df = test_df.head(5).drop(
        columns=["Churn"]
    )

    # Step 2: Create input directory
    input_path = (
        PROJECT_ROOT / "data" / "prediction" / "new_customers.csv"
    )

    input_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 3: Save sample input
    sample_df.to_csv(
        input_path,
        index=False
    )

    # Step 4: Configure pipeline
    config = PredictionPipelineConfig(
        input_path=input_path,
        output_path=(
            PROJECT_ROOT / "reports" / "customer_predictions.csv"
        )
    )

    # Step 5: Initialize pipeline
    pipeline = PredictionPipeline(config)

    # Step 6: Execute complete pipeline
    output = pipeline.run()

    # Step 7: Inspect results
    print("\n========== BATCH PREDICTION RESULTS ==========")

    print(
        output["results"].to_string(index=False)
    )

    print(
        f"\nPredictions saved at: {output['output_path']}"
    )

    # Step 8: Verify results
    assert len(output["results"]) == 5

    assert output["output_path"].exists()

    print("\nPrediction pipeline test passed!")


if __name__ == "__main__":
    test_prediction_pipeline()
