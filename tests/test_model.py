
import pandas as pd
from pathlib import Path

from src.models.train import ModelTraining

PROJECT_ROOT = Path(__file__).resolve().parents[1]

train_df = pd.read_csv(
    PROJECT_ROOT / "data" / "interim" / "train.csv"
)

trainer = ModelTraining()

# Step 1: Evaluate candidate models
results = trainer.train_models(train_df)

# Step 2: Select and save best model
best_model_name, best_pipeline = trainer.select_best_model(
    train_df,
    results
)

print("\nBest Model:", best_model_name)

print(
    "Saved Model:",
    trainer.config.model_path
)

print("\nModel Pipeline:")
print(best_pipeline)
