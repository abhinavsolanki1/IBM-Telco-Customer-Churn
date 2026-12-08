# IBM Telco Customer Churn Prediction

An end-to-end Machine Learning project that predicts customer churn using supervised learning, feature engineering, model evaluation, reusable ML pipelines, and an interactive Streamlit application.

## Project Overview

Customer churn occurs when customers discontinue a company's services. Identifying customers who are likely to leave can help businesses develop retention strategies and improve customer relationships.

This project builds a complete machine learning workflow using the IBM Telco Customer Churn dataset.

The project covers:

- Data ingestion and validation
- Exploratory data analysis
- Feature engineering
- Data cleaning and preprocessing
- Comparison of nine classification algorithms
- Stratified five-fold cross-validation
- Automated model selection using F1-score
- Model evaluation on held-out test data
- Individual customer churn prediction
- Batch customer prediction
- Interactive Streamlit dashboard
- Automated testing

## Application Features

### 1. Individual Customer Prediction

Enter customer information through an interactive form and receive:

- Predicted churn classification
- Estimated churn probability
- Classification threshold information
- Prediction summary

### 2. Batch Customer Prediction

Upload a CSV containing multiple customer records to:

- Generate predictions in bulk
- View predicted churn and retention counts
- Calculate the predicted churn rate
- View customer-level prediction probabilities
- Download prediction results as CSV

### 3. Model Performance Dashboard

View the performance of the selected model on the held-out test dataset:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve

## Machine Learning Workflow

1. Data ingestion
2. Train-test splitting
3. Data validation
4. Feature engineering
5. Data cleaning and preprocessing
6. Model experimentation using stratified five-fold cross-validation
7. Model selection using mean cross-validation F1-score
8. Final model training
9. Held-out test-set evaluation
10. Individual and batch prediction

The preprocessing operations are integrated into the model pipeline to prevent data leakage during cross-validation.

## Feature Engineering

Four additional features are created from the original customer attributes:

| Feature | Description |
|---|---|
| TenureGroup | Groups customers according to their tenure |
| ServiceCount | Counts the services subscribed to by each customer |
| FamilyIndicator | Indicates whether the customer has a partner or dependents |
| ContractIndicator | Distinguishes month-to-month contracts from longer-term contracts |

These features are combined with the original customer predictors before model training and prediction.

## Models Compared

Nine classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Extra Trees
5. AdaBoost
6. Gradient Boosting
7. XGBoost
8. Support Vector Machine
9. K-Nearest Neighbors

The selected model was **Logistic Regression**, based on the highest mean cross-validation F1-score.

## Model Performance

Final evaluation on the held-out test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 80.34% |
| Precision | 66.11% |
| Recall | 53.21% |
| F1-score | 58.96% |
| ROC-AUC | 84.53% |
| Average Precision | 65.08% |

- **Selected Model:** Logistic Regression
- **Cross-validation:** Stratified 5-Fold
- **Model Selection Metric:** F1-score

These metrics represent the latest completed training and evaluation run.

### Model Evaluation Considerations

Although the model achieves an ROC-AUC of 84.53%, its recall is 53.21%.

This indicates that there is room to improve the identification of customers who actually churn.

Potential improvements include:

- Class-weight optimization
- Decision threshold tuning
- Hyperparameter optimization
- Additional feature engineering
- Model calibration
- Business-cost-based evaluation

The held-out test dataset should remain reserved for final evaluation rather than repeated model tuning.

## Automated Testing

The project includes automated tests for important components of the machine learning workflow.

The current test suite completed successfully:

**5 tests passed, 0 failures.**

Tested components include:

- Model evaluation
- Feature engineering
- Customer prediction
- Prediction pipeline
- Data preprocessing

Run the tests using:

```bash
python -m pytest -v
```

## Technology Stack

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- PyYAML
- Pytest
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
IBM-Telco-Customer-Churn/
│
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── prediction/
│
├── artifacts/
│
├── notebooks/
│
├── reports/
│
├── logs/
│
├── src/
│   ├── data/
│   │   ├── ingestion.py
│   │   └── validation.py
│   │
│   ├── features/
│   │   ├── build_features.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   ├── pipelines/
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   │
│   └── utils/
│       ├── common.py
│       ├── exceptions.py
│       └── logger.py
│
├── tests/
│
├── app.py
├── config.yaml
├── requirements.txt
├── pyproject.toml
├── README.md
└── .gitignore
```

Generated datasets, trained model artifacts, logs, and evaluation reports are excluded from version control through `.gitignore`.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/abhinavsolanki1/IBM-Telco-Customer-Churn.git
cd IBM-Telco-Customer-Churn
```

### 2. Create a Conda environment

```bash
conda create -n telco_churn python=3.12
conda activate telco_churn
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install the project in editable mode

```bash
python -m pip install -e .
```

## Dataset Setup

Place the IBM Telco Customer Churn CSV file inside:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The dataset is not included in this repository.

## Running the Project

### Run the complete training pipeline

```bash
python -m src.pipelines.train_pipeline
```

This executes data ingestion, validation, model training, model selection, and evaluation.

### Run the batch prediction pipeline

```bash
python -m src.pipelines.predict_pipeline
```

The configured prediction input is:

```text
data/prediction/new_customers.csv
```

The prediction output is saved to:

```text
reports/customer_predictions.csv
```

### Launch the Streamlit application

```bash
streamlit run app.py
```

### Run automated tests

```bash
python -m pytest -v
```

## Future Improvements

- Improved model explainability using SHAP
- Advanced hyperparameter optimization
- Experiment tracking using MLflow
- Model versioning
- Automated model retraining
- Cloud deployment
- Enhanced application monitoring

## Author

**Abhinav Solanki**

GitHub: https://github.com/abhinavsolanki1

## Disclaimer

This project is developed for educational and portfolio purposes. Model predictions are estimates and should not be treated as guaranteed customer behavior.