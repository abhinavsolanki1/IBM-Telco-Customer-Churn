
import streamlit as st
import pandas as pd

from src.models.predict import ModelPrediction


# ==================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# 2. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_prediction_model():

    predictor = ModelPrediction()
    model = predictor.load_model()

    return predictor, model


# ==================================================
# 3. APPLICATION HEADER
# ==================================================

st.title("📊 Telco Customer Churn Prediction")

st.markdown(
    """
    Predict whether a telecom customer is likely to leave
    the service using our trained Machine Learning model.
    """
)

st.divider()


# ==================================================
# 4. CUSTOMER INPUT FORM
# ==================================================

st.subheader("Enter Customer Information")

with st.form("customer_prediction_form"):

    st.markdown("### Customer Details")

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
            "Tenure (months)",
            min_value=0,
            max_value=100,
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

    st.markdown("### Internet and Additional Services")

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

    st.markdown("### Billing Information")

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
        use_container_width=True
    )


# ==================================================
# 5. GENERATE PREDICTION
# ==================================================

if predict_button:

    try:

        # Prepare customer input
        customer_data = {

            "customerID": customer_id,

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

        # Load model
        with st.spinner("Loading trained model..."):

            predictor, model = load_prediction_model()

        # Generate prediction
        with st.spinner("Predicting customer churn..."):

            results = predictor.predict(
                input_df,
                model=model
            )

        result = results.iloc[0]

        churn_prediction = result["predicted_churn"]

        churn_probability = result[
            "churn_probability_percent"
        ]

        # Display result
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
            min(max(float(churn_probability) / 100, 0.0), 1.0)
        )

        if churn_prediction == "Yes":

            st.error(
                "⚠️ This customer is predicted to churn."
            )

            st.write(
                "The business may consider reviewing this "
                "customer's service experience and retention options."
            )

        else:

            st.success(
                "✅ This customer is predicted to stay."
            )

            st.write(
                "The model currently predicts a lower likelihood "
                "of customer churn."
            )

        # Display prediction details
        st.markdown("### Prediction Details")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:

        st.error(
            f"Prediction failed: {str(e)}"
        )


# ==================================================
# 6. APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(
    "IBM Telco Customer Churn | Machine Learning Project"
)
