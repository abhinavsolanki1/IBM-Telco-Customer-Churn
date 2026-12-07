
import pandas as pd

from src.features.preprocessing import DataPreprocessing


def test_data_preprocessing_pipeline():

    train_df = pd.read_csv("data/interim/train.csv")
    test_df = pd.read_csv("data/interim/test.csv")

    processor = DataPreprocessing()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = processor.initiate_data_preprocessing(
        train_df,
        test_df
    )

    # Check dimensions
    assert X_train.shape[0] == len(train_df)
    assert X_test.shape[0] == len(test_df)

    assert X_train.shape[1] == X_test.shape[1]

    # Check target dimensions
    assert len(y_train) == len(train_df)
    assert len(y_test) == len(test_df)

    # Check numerical output
    assert X_train.shape[1] > 0

    # Check missing values
    assert not pd.isna(X_train).any()
    assert not pd.isna(X_test).any()

    # Check fitted preprocessor
    assert hasattr(preprocessor, "transformers_")

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nPreprocessing pipeline test passed!")
