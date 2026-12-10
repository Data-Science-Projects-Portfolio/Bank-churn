# ============================================ churn prediction application ==================  Created By Betty==========================
# BANK CUSTOMER CHURN PREDICTION APPLICATION
# ============================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import shap
import matplotlib.pyplot as plt
import numpy as np

# ============================================
# APPLICATION CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Bank Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# ============================================
# LOAD TRAINED MODEL
# ============================================

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "churn_prediction_model.joblib"
    )

    threshold = joblib.load(
        BASE_DIR / "churn_decision_threshold.joblib"
    )

    return model, threshold


try:
    model, threshold = load_model()
except Exception as error:
    st.error(f"Unable to load the prediction model: {error}")
    st.stop()

# ============================================
# APPLICATION HEADER
# ============================================

st.title("🏦 Bank Customer Churn Prediction")

st.write(
    "This application uses machine learning to "
    "identify customers who may be at risk of "
    "leaving the bank."
)

st.divider()

st.subheader("Customer Churn Risk Assessment")

st.info(
    "Enter customer information below to "
    "generate a churn prediction."
)

st.success("Machine learning model loaded successfully!")

# ============================================
# CUSTOMER INFORMATION INPUT FORM 
# We want bank employees to enter customer details and generate predictions.
# ============================================

st.divider()

st.subheader("Enter Customer Information")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            min_value=350,
            max_value=850,
            value=650
        )

        country = st.selectbox(
            "Country",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Customer Age",
            min_value=18,
            max_value=100,
            value=35
        )

        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=10,
            value=5
        )

    with col2:

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=50000.0
        )

        products_number = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=1
        )

        credit_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"]
        )

        active_member = st.selectbox(
            "Active Member?",
            ["Yes", "No"]
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0
        )

    predict_button = st.form_submit_button(
        "Predict Customer Churn"
    )

# ============================================
# CUSTOMER CHURN PREDICTION
# ============================================

if predict_button:

    # Convert customer inputs into model format
    customer_data = pd.DataFrame({
        "credit_score": [credit_score],
        "country": [country],
        "gender": [gender],
        "age": [age],
        "tenure": [tenure],
        "balance": [balance],
        "products_number": [products_number],
        "credit_card": [1 if credit_card == "Yes" else 0],
        "active_member": [1 if active_member == "Yes" else 0],
        "estimated_salary": [estimated_salary]
    })

    # Generate churn probability
    churn_probability = model.predict_proba(
        customer_data
    )[0][1]

    # Apply optimized decision threshold
    predicted_churn = int(
        churn_probability >= threshold
    )

    # Assign provisional risk categories
    if churn_probability < 0.20:
        risk_category = "Low"
    elif churn_probability < 0.50:
        risk_category = "Medium"
    else:
        risk_category = "High"

    # ============================================
    # DISPLAY PREDICTION RESULTS
    # ============================================

    st.divider()

    st.subheader("Customer Churn Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.2%}"
        )

    with col2:
        st.metric(
            "Risk Category",
            risk_category
        )

    with col3:
        st.metric(
            "Predicted Churn",
            "Yes" if predicted_churn == 1 else "No"
        )

    # Display prediction message
    if predicted_churn == 1:

        st.warning(
            "This customer is predicted to be at risk "
            "of leaving the bank. Consider reviewing "
            "the customer's retention needs."
        )

    else:

        st.success(
            "This customer is not currently predicted "
            "to churn based on the information provided."
        )
    # ============================================
    # SHAP EXPLAINABILITY
    # ============================================

    st.divider()
    st.subheader("Understanding This Prediction")

    try:
        # Extract trained preprocessing and classifier
        fitted_preprocessor = model.named_steps["preprocessor"]
        fitted_classifier = model.named_steps["model"]

        # Transform customer information
        transformed_customer = fitted_preprocessor.transform(
            customer_data
        )

        # Retrieve transformed feature names
        feature_names = (
            fitted_preprocessor.get_feature_names_out()
        )

        # Prepare transformed data
        transformed_df = pd.DataFrame(
            transformed_customer,
            columns=feature_names
        )

        # Calculate SHAP values
        explainer = shap.TreeExplainer(fitted_classifier)
        shap_values = explainer(transformed_df)

        # Display SHAP waterfall chart
        st.write("### Factors Influencing Churn Risk")

        fig, ax = plt.subplots(figsize=(10, 6))

        shap.plots.waterfall(
            shap_values[0],
            max_display=10,
            show=False
        )

        st.pyplot(plt.gcf())
        plt.close("all")

        # ============================================
        # WRITTEN EXPLANATIONS
        # ============================================

        st.write("### Prediction Explanation")

        feature_impacts = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": shap_values.values[0]
        })

        feature_impacts["Absolute Impact"] = (
            feature_impacts["SHAP Value"].abs()
        )

        feature_impacts = feature_impacts.sort_values(
            "Absolute Impact",
            ascending=False
        )

        top_factors = feature_impacts.head(5)

        st.write(
            "The following customer characteristics "
            "had the strongest influence on this prediction:"
        )

        for _, row in top_factors.iterrows():

            feature = row["Feature"].replace(
                "num__", ""
            ).replace(
                "cat__", ""
            ).replace("_", " ").title()

            if row["SHAP Value"] > 0:
                direction = "increased"
            else:
                direction = "decreased"

            st.write(
                f"• **{feature}** {direction} "
                "the model's churn risk score."
            )

    except Exception as error:
        st.error(
            f"Unable to generate SHAP explanations: {error}"
        )

    # ============================================
    # CUSTOMER RETENTION RECOMMENDATIONS
    # ============================================

    st.divider()
    st.subheader("Recommended Retention Actions")

    recommendations = []

    if active_member == "No":
        recommendations.append(
            "Contact the customer to understand why "
            "their banking activity has decreased."
        )

    if products_number == 1:
        recommendations.append(
            "Review whether additional banking products "
            "could meet the customer's financial needs."
        )

    if products_number >= 3:
        recommendations.append(
            "Review the customer's existing products "
            "to identify possible dissatisfaction, "
            "fees or service concerns."
        )

    if balance > 100000:
        recommendations.append(
            "Consider a personalized relationship review "
            "to understand the customer's banking needs."
        )

    if predicted_churn == 1:
        recommendations.append(
            "Prioritize a customer engagement review "
            "and assess appropriate retention support."
        )

    if not recommendations:
        recommendations.append(
            "Continue regular customer engagement "
            "and monitor changes in account activity."
        )

    for recommendation in recommendations:
        st.write(f"• {recommendation}")

    st.caption(
        "Recommendations are illustrative business rules, "
        "not individually validated retention treatments. "
        "Model explanations show associations, not causation."
    )

## use this to run the code  python -m streamlit run app.py and open application 