import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.models.predict import ModelPrediction
from src.utils.common import read_yaml


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CONFIG = read_yaml()

REPORT_DIRECTORY = (
    PROJECT_ROOT / CONFIG["evaluation"]["report_path"]
)

REPORT_PATH = (
    REPORT_DIRECTORY
    / CONFIG["evaluation"]["report_filename"]
)

CONFUSION_MATRIX_PATH = (
    REPORT_DIRECTORY
    / CONFIG["evaluation"]["confusion_matrix_filename"]
)

ROC_CURVE_PATH = (
    REPORT_DIRECTORY
    / CONFIG["evaluation"]["roc_curve_filename"]
)

PR_CURVE_PATH = (
    REPORT_DIRECTORY
    / CONFIG["evaluation"]["precision_recall_curve_filename"]
)

CLASSIFICATION_THRESHOLD = float(
    CONFIG["prediction"]["classification_threshold"]
)

POSITIVE_CLASS = CONFIG["prediction"]["positive_class"]

NEGATIVE_CLASS = CONFIG["prediction"]["negative_class"]

MODEL_PATH = (
    PROJECT_ROOT / CONFIG["training"]["best_model_path"]
)

CV_FOLDS = CONFIG["training"]["cv_folds"]

SCORING_METRIC = CONFIG["training"]["scoring_metric"]


# ============================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .sub-title {
        font-size: 16px;
        color: #808495;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 600;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_prediction_model():

    predictor = ModelPrediction()

    model = predictor.load_model()

    return predictor, model


# ============================================================
# 5. LOAD MODEL EVALUATION REPORT
# ============================================================

@st.cache_data
def load_evaluation_report():

    if not REPORT_PATH.exists():
        return None

    with open(
        REPORT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ============================================================
# 6. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '📊 Telco Customer Churn Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'An End-to-End Machine Learning Application '
    'for Customer Churn Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 Telco ML")

    st.caption("Customer Churn Prediction System")

    st.divider()

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Select Application Section",
        [
            "Individual Prediction",
            "Batch Prediction",
            "Model Performance"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Model Information")

    try:

        if MODEL_PATH.exists():

            _, loaded_model = load_prediction_model()

            classifier = loaded_model.named_steps["classifier"]

            model_name = type(classifier).__name__

            st.write(f"**Algorithm:** {model_name}")

        else:

            st.warning("Trained model not found.")

    except Exception as error:

        st.warning(f"Model information unavailable: {error}")

    st.write(
        f"**Training:** {CV_FOLDS}-Fold Cross Validation"
    )

    st.write(
        f"**Selection Metric:** {SCORING_METRIC.upper()}"
    )

    st.write(
        f"**Classification Threshold:** "
        f"{CLASSIFICATION_THRESHOLD:.2f}"
    )

    st.divider()

    st.caption("IBM Telco Customer Churn ML Project")


# ============================================================
# 8. INDIVIDUAL CUSTOMER PREDICTION
# ============================================================

if selected_page == "Individual Prediction":

    st.header("👤 Individual Customer Prediction")

    st.write(
        "Enter customer information to predict the likelihood "
        "of customer churn."
    )

    with st.form("customer_prediction_form"):

        st.subheader("Customer Details")

        col1, col2, col3 = st.columns(3)

        with col1:

            customer_id = st.text_input(
                "Customer ID",
                value="NEW-CUSTOMER-001"
            )

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col2:

            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        with col3:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

        st.divider()

        st.subheader("Internet and Additional Services")

        col1, col2, col3 = st.columns(3)

        with col1:

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        with col3:

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        st.divider()

        st.subheader("Billing Information")

        col1, col2 = st.columns(2)

        with col1:

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                value=70.0,
                step=1.0
            )

        with col2:

            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0,
                step=1.0
            )

        st.divider()

        predict_button = st.form_submit_button(
            "🔍 Predict Customer Churn",
            width="stretch"
        )

    # --------------------------------------------------------
    # GENERATE INDIVIDUAL PREDICTION
    # --------------------------------------------------------

    if predict_button:

        try:

            if not customer_id.strip():

                st.error("Customer ID cannot be empty.")

            else:

                customer_data = {

                    "customerID": customer_id.strip(),

                    "gender": gender,
                    "SeniorCitizen": senior_citizen,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,

                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,

                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,

                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,

                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges

                }

                input_df = pd.DataFrame([customer_data])

                with st.spinner("Generating prediction..."):

                    predictor, model = load_prediction_model()

                    results = predictor.predict(
                        input_df,
                        model=model
                    )

                result = results.iloc[0]

                churn_prediction = result["predicted_churn"]

                churn_probability = float(
                    result["churn_probability_percent"]
                )

                st.divider()

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Churn",
                        churn_prediction
                    )

                with col2:

                    st.metric(
                        "Churn Probability",
                        f"{churn_probability:.2f}%"
                    )

                st.progress(
                    min(
                        max(churn_probability / 100, 0.0),
                        1.0
                    )
                )

                st.caption(
                    f"Classification threshold: "
                    f"{CLASSIFICATION_THRESHOLD:.2f}"
                )

                if churn_prediction == POSITIVE_CLASS:

                    st.error(
                        "⚠️ Model predicts that this customer "
                        "may churn."
                    )

                    st.write(
                        "Consider reviewing the customer's service "
                        "experience and possible retention options."
                    )

                else:

                    st.success(
                        "✅ Model predicts that this customer "
                        "will stay."
                    )

                    st.write(
                        "The estimated churn probability is below "
                        "the current classification threshold."
                    )

                st.subheader("Prediction Details")

                st.dataframe(
                    results,
                    width="stretch",
                    hide_index=True
                )

        except Exception as error:

            st.error(
                f"Prediction failed: {str(error)}"
            )


# ============================================================
# 9. BATCH CUSTOMER PREDICTION
# ============================================================

elif selected_page == "Batch Prediction":

    st.header("📂 Batch Customer Prediction")

    st.write(
        "Upload a CSV file containing multiple customer records "
        "to generate churn predictions."
    )

    st.info(
        "Upload customer features only. Do not include the "
        "Churn target column."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(uploaded_file)

            if batch_df.empty:

                st.error("The uploaded CSV file is empty.")

            elif "Churn" in batch_df.columns:

                st.error(
                    "Remove the Churn column before uploading. "
                    "The prediction model expects customer "
                    "features only."
                )

            else:

                st.subheader("Uploaded Dataset")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Total Customers",
                    len(batch_df)
                )

                col2.metric(
                    "Input Features",
                    len(batch_df.columns)
                )

                st.dataframe(
                    batch_df.head(10),
                    width="stretch"
                )

                if st.button(
                    "🚀 Generate Batch Predictions",
                    width="stretch"
                ):

                    with st.spinner(
                        "Generating predictions for all customers..."
                    ):

                        predictor, model = load_prediction_model()

                        batch_results = predictor.predict(
                            batch_df,
                            model=model
                        )

                    st.success(
                        f"Successfully predicted "
                        f"{len(batch_results)} customers!"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        batch_results,
                        width="stretch",
                        hide_index=True
                    )

                    # ----------------------------------------
                    # SUMMARY METRICS
                    # ----------------------------------------

                    total_customers = len(batch_results)

                    churned_customers = int(
                        (
                            batch_results["predicted_churn"]
                            == POSITIVE_CLASS
                        ).sum()
                    )

                    retained_customers = int(
                        (
                            batch_results["predicted_churn"]
                            == NEGATIVE_CLASS
                        ).sum()
                    )

                    churn_rate = (
                        churned_customers / total_customers
                    ) * 100

                    st.divider()

                    st.subheader("Batch Prediction Summary")

                    col1, col2, col3, col4 = st.columns(4)

                    col1.metric(
                        "Total Customers",
                        total_customers
                    )

                    col2.metric(
                        "Predicted Churn",
                        churned_customers
                    )

                    col3.metric(
                        "Predicted Retention",
                        retained_customers
                    )

                    col4.metric(
                        "Predicted Churn Rate",
                        f"{churn_rate:.2f}%"
                    )

                    # ----------------------------------------
                    # DOWNLOAD RESULTS
                    # ----------------------------------------

                    csv_data = batch_results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Prediction Results",
                        data=csv_data,
                        file_name="customer_churn_predictions.csv",
                        mime="text/csv",
                        width="stretch"
                    )

        except Exception as error:

            st.error(
                f"Batch prediction failed: {str(error)}"
            )


# ============================================================
# 10. MODEL PERFORMANCE DASHBOARD
# ============================================================

elif selected_page == "Model Performance":

    st.header("📈 Model Performance Dashboard")

    st.write(
        "Performance of the selected machine learning model "
        "on the held-out test dataset."
    )

    try:

        report = load_evaluation_report()

        if report is None:

            st.warning(
                "Evaluation report not found. "
                "Run the training pipeline first."
            )

        else:

            # ------------------------------------------------
            # MODEL INFORMATION
            # ------------------------------------------------

            st.subheader("Model Information")

            model_name = report.get(
                "model_name",
                "Selected Model"
            )

            report_threshold = report.get(
                "classification_threshold",
                CLASSIFICATION_THRESHOLD
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Selected Model",
                model_name
            )

            col2.metric(
                "Classification Threshold",
                f"{float(report_threshold):.2f}"
            )

            # ------------------------------------------------
            # PERFORMANCE METRICS
            # ------------------------------------------------

            metric_names = [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision"
            ]

            metric_values = {}

            for metric in metric_names:

                if metric in report:

                    metric_values[metric] = float(
                        report[metric]
                    )

            if metric_values:

                st.divider()

                st.subheader("Evaluation Metrics")

                columns = st.columns(
                    min(len(metric_values), 3)
                )

                for index, (metric, value) in enumerate(
                    metric_values.items()
                ):

                    columns[index % len(columns)].metric(
                        metric.replace("_", " ").title(),
                        f"{value:.4f}"
                    )

            else:

                st.warning(
                    "No evaluation metrics were found in the report."
                )

            # ------------------------------------------------
            # CONFUSION MATRIX
            # ------------------------------------------------

            st.divider()

            st.subheader("Confusion Matrix")

            if CONFUSION_MATRIX_PATH.exists():

                st.image(
                    str(CONFUSION_MATRIX_PATH),
                    width="stretch"
                )

            else:

                st.warning(
                    "Confusion matrix image not found."
                )

            # ------------------------------------------------
            # ROC CURVE
            # ------------------------------------------------

            st.divider()

            st.subheader("ROC Curve")

            if ROC_CURVE_PATH.exists():

                st.image(
                    str(ROC_CURVE_PATH),
                    width="stretch"
                )

            else:

                st.warning(
                    "ROC curve image not found."
                )

            # ------------------------------------------------
            # PRECISION-RECALL CURVE
            # ------------------------------------------------

            st.divider()

            st.subheader("Precision-Recall Curve")

            if PR_CURVE_PATH.exists():

                st.image(
                    str(PR_CURVE_PATH),
                    width="stretch"
                )

            else:

                st.warning(
                    "Precision-recall curve image not found."
                )

    except Exception as error:

        st.error(
            f"Unable to load model performance: {str(error)}"
        )


# ============================================================
# 11. APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "IBM Telco Customer Churn Prediction | "
    "End-to-End Machine Learning Project"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn and Streamlit."
)
