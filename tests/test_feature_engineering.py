
import pandas as pd

from src.features.build_features import FeatureEngineering


def test_feature_engineering_pipeline():

    # Load datasets
    train_df = pd.read_csv("data/interim/train.csv")
    test_df = pd.read_csv("data/interim/test.csv")

    # Initialize
    engineer = FeatureEngineering()

    # Feature engineering
    train_engineered = engineer.initiate_feature_engineering(train_df)
    test_engineered = engineer.initiate_feature_engineering(test_df)

    # Check feature columns
    new_features = [
        "TenureGroup",
        "ServiceCount",
        "FamilyIndicator",
        "ContractIndicator"
    ]

    assert all(col in train_engineered.columns for col in new_features)
    assert all(col in test_engineered.columns for col in new_features)

    # Check shapes
    assert train_engineered.shape[1] == train_df.shape[1] + 4
    assert test_engineered.shape[1] == test_df.shape[1] + 4

    # Check row counts
    assert train_engineered.shape[0] == train_df.shape[0]
    assert test_engineered.shape[0] == test_df.shape[0]

    # Check target remains unchanged
    assert train_engineered["Churn"].equals(train_df["Churn"])
    assert test_engineered["Churn"].equals(test_df["Churn"])

    print("\nReal dataset feature engineering tests passed!")
