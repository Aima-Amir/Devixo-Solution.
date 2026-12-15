"""
Bonus Deliverable: Streamlit Prediction Interface for Customer Churn
Run with: streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco Customer Churn Predictor", page_icon="📊", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("best_churn_model.joblib")


def build_input_dataframe(inputs: dict) -> pd.DataFrame:
    df = pd.DataFrame([inputs])
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-1 Year", "1-2 Years", "2-4 Years", "4-6 Years"]
    ).astype(str)

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["TotalServices"] = (df[service_cols] == "Yes").sum(axis=1)
    df["AvgMonthlySpend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )
    df["ChargeRatio"] = df["MonthlyCharges"] / (df["AvgMonthlySpend"] + 1e-5)
    return df


st.title("Telecom Customer Churn Prediction System")
st.caption("Devixo Solutions AI/ML Internship — Week 3 End-to-End Machine Learning Project")

model = load_model()

st.sidebar.header("Customer Profile Inputs")
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
tenure = st.sidebar.slider("Tenure (Months)", min_value=0, max_value=72, value=4)
internet_service = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
monthly_charges = st.sidebar.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=89.50)
total_charges = st.sidebar.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=float(round(tenure * monthly_charges, 2)))
online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])

with st.sidebar.expander("Additional Demographics & Add-ons"):
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

user_inputs = {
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
    "TotalCharges": total_charges,
}

if st.button("Predict Customer Churn Risk", type="primary"):
    input_df = build_input_dataframe(user_inputs)
    churn_prob = float(model.predict_proba(input_df)[0][1])
    pred_class = int(churn_prob >= 0.5)

    col1, col2 = st.columns(2)
    col1.metric("Churn Probability", f"{churn_prob * 100:.1f}%")
    col2.metric("Retention Probability", f"{(1 - churn_prob) * 100:.1f}%")

    if pred_class == 1:
        st.error("HIGH CHURN RISK DETECTED — Recommend proactive retention offer (contract upgrade or support bundle).")
    else:
        st.success("LOW CHURN RISK — Customer profile indicates stable retention likelihood.")
