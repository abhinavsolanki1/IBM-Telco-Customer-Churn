
import joblib
import pandas as pd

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
from src.features.build_features import FeatureEngineering

from src.utils.logger import get_logger
from src.utils.exceptions import ProjectException
from src.utils.common import read_yaml


logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG = read_yaml()


# ============================================================
# 1. MODEL TRAINING CONFIGURATION
# ============================================================

@dataclass
class ModelTrainingConfig:

    model_path: Path = (
        PROJECT_ROOT / CONFIG["training"]["best_model_path"]
    )

    random_state: int = CONFIG["project"]["random_state"]

    cv_folds: int = CONFIG["training"]["cv_folds"]

    scoring_metric: str = CONFIG["training"]["scoring_metric"]

    models: tuple = tuple(CONFIG["training"]["models"])

    positive_class: str = CONFIG["prediction"]["positive_class"]

    negative_class: str = CONFIG["prediction"]["negative_class"]


# ============================================================
# 2. MODEL TRAINING COMPONENT
# ============================================================

class ModelTraining:

    def __init__(self, config: ModelTrainingConfig = None):

        self.config = config or ModelTrainingConfig()

        self.preprocessing = DataPreprocessing()

        self.feature_engineering = FeatureEngineering()

        logger.info("ModelTraining initialized")

    # --------------------------------------------------------
    # 2.1 INITIALIZE MODEL REGISTRY
    # --------------------------------------------------------

    def get_models(self):

        try:
            logger.info("Initializing model registry")

            random_state = self.config.random_state

            # Internal model registry.
            # YAML determines which models are selected.
            model_registry = {

                "LogisticRegression": (
                    "Logistic Regression",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=random_state
                    )
                ),

                "DecisionTree": (
                    "Decision Tree",
                    DecisionTreeClassifier(
                        random_state=random_state
                    )
                ),

                "RandomForest": (
                    "Random Forest",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        n_jobs=-1
                    )
                ),

                "ExtraTrees": (
                    "Extra Trees",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        n_jobs=-1
                    )
                ),

                "AdaBoost": (
                    "AdaBoost",
                    AdaBoostClassifier(
                        n_estimators=100,
                        learning_rate=0.5,
                        random_state=random_state
                    )
                ),

                "GradientBoosting": (
                    "Gradient Boosting",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        learning_rate=0.1,
                        random_state=random_state
                    )
                ),

                "XGBoost": (
                    "XGBoost",
                    XGBClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1
                    )
                ),

                "SVM": (
                    "SVM",
                    SVC(
                        probability=True,
                        random_state=random_state
                    )
                ),

                "KNN": (
                    "KNN",
                    KNeighborsClassifier(
                        n_neighbors=5,
                        n_jobs=-1
                    )
                )
            }

            # Validate configured model names.
            unknown_models = [
                model
                for model in self.config.models
                if model not in model_registry
            ]

            if unknown_models:
                raise ValueError(
                    f"Unknown models in config.yaml: {unknown_models}"
                )

            if not self.config.models:
                raise ValueError(
                    "No models configured in config.yaml"
                )

            # Return only configured models.
            models = {
                model_registry[model_key][0]:
                model_registry[model_key][1]
                for model_key in self.config.models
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

    # --------------------------------------------------------
    # 2.2 PREPARE TRAINING DATA
    # --------------------------------------------------------

    def prepare_training_data(self, train_df: pd.DataFrame):

        try:
            logger.info("Preparing training data")

            if not isinstance(train_df, pd.DataFrame):
                raise TypeError(
                    "Training input must be a pandas DataFrame"
                )

            if train_df.empty:
                raise ValueError(
                    "Training dataset is empty"
                )

            # Step 1: Clean raw data.
            cleaned_df = self.preprocessing.clean_data(
                train_df
            )

            # Step 2: Apply deterministic feature engineering.
            engineered_df = (
                self.feature_engineering.initiate_feature_engineering(
                    cleaned_df
                )
            )

            # Step 3: Separate features and target.
            X_train, y_train = (
                self.preprocessing.separate_features_target(
                    engineered_df
                )
            )

            # Step 4: Encode target labels.
            target_mapping = {
                self.config.negative_class: 0,
                self.config.positive_class: 1
            }

            y_train = y_train.map(target_mapping)

            if y_train.isnull().any():
                raise ValueError(
                    "Target contains unexpected class labels"
                )

            # Step 5: Verify both classes exist.
            if y_train.nunique() != 2:
                raise ValueError(
                    "Training data must contain both target classes"
                )

            logger.info(
                f"Training features shape: {X_train.shape}"
            )

            logger.info(
                f"Training target shape: {y_train.shape}"
            )

            logger.info(
                f"Training class distribution: "
                f"{y_train.value_counts().to_dict()}"
            )

            return X_train, y_train

        except Exception as e:

            logger.exception("Training data preparation failed")

            raise ProjectException(
                "Unable to prepare training data",
                original_error=e
            ) from e

    # --------------------------------------------------------
    # 2.3 TRAIN AND EVALUATE CANDIDATE MODELS
    # --------------------------------------------------------

    def train_models(self, train_df: pd.DataFrame):

        try:
            logger.info("Starting model training")

            results = {}

            # Step 1: Prepare training data.
            X_train, y_train = self.prepare_training_data(
                train_df
            )

            # Step 2: Identify numerical and categorical features.
            numerical_columns, categorical_columns = (
                self.preprocessing.get_feature_columns(X_train)
            )

            # Step 3: Create an unfitted preprocessor.
            preprocessor = self.preprocessing.create_preprocessor(
                numerical_columns,
                categorical_columns
            )

            # Step 4: Initialize candidate models.
            models = self.get_models()

            # Step 5: Validate CV configuration.
            if self.config.cv_folds < 2:
                raise ValueError(
                    "Cross-validation requires at least two folds"
                )

            minimum_class_count = int(
                y_train.value_counts().min()
            )

            if self.config.cv_folds > minimum_class_count:
                raise ValueError(
                    f"CV folds ({self.config.cv_folds}) cannot exceed "
                    f"the smallest class count ({minimum_class_count})"
                )

            # Step 6: Configure stratified cross-validation.
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state
            )

            # Step 7: Define evaluation metrics.
            scoring = {
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc"
            }

            if self.config.scoring_metric not in scoring:
                raise ValueError(
                    "Unsupported model selection metric: "
                    f"{self.config.scoring_metric}"
                )

            # Step 8: Train and evaluate every candidate.
            for model_name, model in models.items():

                try:
                    logger.info(
                        f"Training model: {model_name}"
                    )

                    # Preprocessing is inside the pipeline.
                    # cross_validate fits it independently in every fold.
                    pipeline = Pipeline(
                        steps=[
                            ("preprocessor", preprocessor),
                            ("classifier", model)
                        ]
                    )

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
                            float(
                                scores[f"test_{metric}"].mean()
                            )
                        )

                        results[model_name][f"std_{metric}"] = (
                            float(
                                scores[f"test_{metric}"].std()
                            )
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

            # Step 9: Ensure at least one model succeeded.
            successful_models = [
                model_name
                for model_name, metrics in results.items()
                if f"mean_{self.config.scoring_metric}" in metrics
            ]

            if not successful_models:
                raise RuntimeError(
                    "All candidate models failed"
                )

            logger.info(
                f"Successful candidate models: {successful_models}"
            )

            logger.info(
                "Model training and cross-validation completed"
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

    # --------------------------------------------------------
    # 2.4 SELECT AND SAVE THE BEST MODEL
    # --------------------------------------------------------

    def select_best_model(
        self,
        train_df: pd.DataFrame,
        results: dict
    ):

        try:
            logger.info("Starting best model selection")

            # Step 1: Identify successful models.
            selection_key = (
                f"mean_{self.config.scoring_metric}"
            )

            successful_models = {
                model_name: metrics
                for model_name, metrics in results.items()
                if selection_key in metrics
            }

            if not successful_models:
                raise ValueError(
                    "No successful models available for selection"
                )

            # Step 2: Select highest scoring candidate.
            best_model_name = max(
                successful_models,
                key=lambda model: (
                    successful_models[model][selection_key]
                )
            )

            best_score = (
                successful_models[best_model_name][selection_key]
            )

            logger.info(
                f"Best model selected: {best_model_name} | "
                f"{self.config.scoring_metric}: {best_score:.4f}"
            )

            # Step 3: Prepare the complete training dataset again.
            X_train, y_train = self.prepare_training_data(
                train_df
            )

            # Step 4: Identify feature columns.
            numerical_columns, categorical_columns = (
                self.preprocessing.get_feature_columns(X_train)
            )

            # Step 5: Create a fresh preprocessor.
            preprocessor = self.preprocessing.create_preprocessor(
                numerical_columns,
                categorical_columns
            )

            # Step 6: Retrieve a fresh selected classifier.
            models = self.get_models()

            best_classifier = models[best_model_name]

            # Step 7: Build complete model pipeline.
            best_pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", best_classifier)
                ]
            )

            # Step 8: Fit selected pipeline on all training data.
            logger.info(
                "Fitting selected model on complete training data"
            )

            best_pipeline.fit(
                X_train,
                y_train
            )

            # Step 9: Save complete pipeline.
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

            logger.info(
                "Saved pipeline includes feature preprocessing "
                "and the trained classifier"
            )

            return best_model_name, best_pipeline

        except Exception as e:

            logger.exception("Best model selection failed")

            raise ProjectException(
                "Unable to select and save best model",
                original_error=e
            ) from e
