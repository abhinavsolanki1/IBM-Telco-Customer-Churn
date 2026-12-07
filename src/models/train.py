
import pandas as pd
import joblib

from pathlib import Path
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from xgboost import XGBClassifier

from src.features.preprocessing import DataPreprocessing
from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------
# 1. MODEL TRAINING CONFIGURATION
# --------------------------------------------------

@dataclass
class ModelTrainingConfig:

    model_path: Path = (
        PROJECT_ROOT / "artifacts" / "best_model.pkl"
    )

    random_state: int = 42

    cv_folds: int = 5

    scoring_metric: str = "f1"


# --------------------------------------------------
# 2. MODEL TRAINING COMPONENT
# --------------------------------------------------

class ModelTraining:

    def __init__(self, config: ModelTrainingConfig = None):

        self.config = config or ModelTrainingConfig()

        logger.info("ModelTraining initialized")

    # --------------------------------------------------
    # 2.1 INITIALIZE MODEL REGISTRY
    # --------------------------------------------------

    def get_models(self):

        try:
            logger.info("Initializing model registry")

            models = {

                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    random_state=self.config.random_state
                ),

                "Decision Tree": DecisionTreeClassifier(
                    random_state=self.config.random_state
                ),

                "Random Forest": RandomForestClassifier(
                    n_estimators=200,
                    random_state=self.config.random_state,
                    n_jobs=-1
                ),

                "Extra Trees": ExtraTreesClassifier(
                    n_estimators=200,
                    random_state=self.config.random_state,
                    n_jobs=-1
                ),

                "AdaBoost": AdaBoostClassifier(
                    n_estimators=100,
                    learning_rate=0.5,
                    random_state=self.config.random_state
                ),

                "Gradient Boosting": GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    random_state=self.config.random_state
                ),

                "XGBoost": XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=self.config.random_state,
                    n_jobs=-1
                ),

                "SVM": SVC(
                    random_state=self.config.random_state
                ),

                "KNN": KNeighborsClassifier(
                    n_neighbors=5,
                    n_jobs=-1
                )
            }

            logger.info(
                f"Model registry created: {list(models.keys())}"
            )

            return models

        except Exception as e:

            logger.exception("Model registry creation failed")

            raise ProjectException(
                "Unable to initialize models",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.2 TRAIN AND EVALUATE CANDIDATE MODELS
    # --------------------------------------------------

    def train_models(self, train_df: pd.DataFrame):

        try:
            logger.info("Starting model training")

            results = {}

            # Step 1: Initialize preprocessing
            preprocessing = DataPreprocessing()

            # Step 2: Clean training data
            train_df = preprocessing.clean_data(train_df)

            # Step 3: Separate features and target
            X_train, y_train = (
                preprocessing.separate_features_target(train_df)
            )

            # Step 4: Encode target
            y_train = y_train.map({
                "No": 0,
                "Yes": 1
            })

            if y_train.isnull().any():
                raise ValueError(
                    "Target contains unexpected values"
                )

            # Step 5: Identify feature types
            numerical_columns, categorical_columns = (
                preprocessing.get_feature_columns(X_train)
            )

            # Step 6: Create unfitted preprocessor
            preprocessor = preprocessing.create_preprocessor(
                numerical_columns,
                categorical_columns
            )

            # Step 7: Retrieve candidate models
            models = self.get_models()

            # Step 8: Configure stratified cross-validation
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state
            )

            # Step 9: Define evaluation metrics
            scoring = {
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc"
            }

            if self.config.scoring_metric not in scoring:
                raise ValueError(
                    f"Unsupported selection metric: "
                    f"{self.config.scoring_metric}"
                )

            # Step 10: Train and evaluate each model
            for model_name, model in models.items():

                try:
                    logger.info(
                        f"Training model: {model_name}"
                    )

                    pipeline = Pipeline([
                        ("preprocessor", preprocessor),
                        ("classifier", model)
                    ])

                    scores = cross_validate(
                        estimator=pipeline,
                        X=X_train,
                        y=y_train,
                        cv=cv,
                        scoring=scoring,
                        return_train_score=False,
                        n_jobs=1,
                        error_score="raise"
                    )

                    results[model_name] = {}

                    for metric in scoring:

                        results[model_name][f"mean_{metric}"] = (
                            float(scores[f"test_{metric}"].mean())
                        )

                        results[model_name][f"std_{metric}"] = (
                            float(scores[f"test_{metric}"].std())
                        )

                    logger.info(
                        f"{model_name} completed | "
                        f"F1: {results[model_name]['mean_f1']:.4f} | "
                        f"ROC-AUC: "
                        f"{results[model_name]['mean_roc_auc']:.4f}"
                    )

                except Exception as e:

                    logger.exception(
                        f"Training failed for {model_name}"
                    )

                    results[model_name] = {
                        "error": str(e)
                    }

            # Step 11: Check whether any model succeeded
            if not any(
                "mean_f1" in result
                for result in results.values()
            ):

                raise RuntimeError(
                    "All candidate models failed"
                )

            logger.info(
                "Model training and evaluation completed successfully"
            )

            return results

        except Exception as e:

            logger.exception(
                "Model training pipeline failed"
            )

            raise ProjectException(
                "Unable to complete model training",
                original_error=e
            ) from e

    # --------------------------------------------------
    # 2.3 SELECT AND SAVE THE BEST MODEL
    # --------------------------------------------------

    def select_best_model(self, train_df: pd.DataFrame, results: dict):

        try:
            logger.info("Starting best model selection")

            # Step 1: Find successful models
            selection_key = f"mean_{self.config.scoring_metric}"

            successful_models = {
                model_name: metrics
                for model_name, metrics in results.items()
                if selection_key in metrics
            }

            if not successful_models:
                raise ValueError(
                    "No successful models available for selection"
                )

            # Step 2: Select the model with the highest configured metric
            best_model_name = max(
                successful_models,
                key=lambda model: successful_models[model][selection_key]
            )

            best_score = successful_models[best_model_name][selection_key]

            logger.info(
                f"Best model selected: {best_model_name} | "
                f"{self.config.scoring_metric}: {best_score:.4f}"
            )

            # Step 3: Prepare training data
            preprocessing = DataPreprocessing()

            train_df = preprocessing.clean_data(train_df)

            X_train, y_train = (
                preprocessing.separate_features_target(train_df)
            )

            y_train = y_train.map({
                "No": 0,
                "Yes": 1
            })

            if y_train.isnull().any():
                raise ValueError(
                    "Unexpected target values found"
                )

            # Step 4: Identify feature types
            numerical_columns, categorical_columns = (
                preprocessing.get_feature_columns(X_train)
            )

            # Step 5: Create a fresh preprocessor
            preprocessor = preprocessing.create_preprocessor(
                numerical_columns,
                categorical_columns
            )

            # Step 6: Retrieve selected classifier
            models = self.get_models()

            best_classifier = models[best_model_name]

            # Step 7: Create complete pipeline
            best_pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", best_classifier)
            ])

            # Step 8: Fit on complete training dataset
            logger.info(
                "Fitting selected model on full training data"
            )

            best_pipeline.fit(X_train, y_train)

            # Step 9: Save fitted pipeline
            self.config.model_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            joblib.dump(
                best_pipeline,
                self.config.model_path
            )

            logger.info(
                f"Best model saved successfully: "
                f"{self.config.model_path}"
            )

            return best_model_name, best_pipeline

        except Exception as e:

            logger.exception("Best model selection failed")

            raise ProjectException(
                "Unable to select and save best model",
                original_error=e
            ) from e
