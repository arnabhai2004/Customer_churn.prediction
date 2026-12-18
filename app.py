import streamlit as st
import pandas as pd
import joblib
import os

st.title("Customer Churn Prediction")

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "churn_final_model.pkl")

try:
    model = joblib.load(model_path)
except Exception as e:
    st.error("churn_final_model.pkl load hocche na. Model ta abar train kore notun pkl banao.")
    st.stop()

# Customer information
age = st.number_input("Age", 18, 100, 40)

gender = st.selectbox(
    "Gender", ["Male", "Female"]
)

tenure = st.number_input(
    "Tenure", 0, 130, 12
)

charges = st.number_input(
    "Monthly Charges", value=70.0
)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-Month", "One-Year", "Two-Year"]
)

internet = st.selectbox(
    "Internet Service",
    ["Fiber Optic", "DSL", "None"]
)

if internet == "None":
    tech_support = "No"
else:
    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No"]
    )

# Prediction button
if st.button("Predict"):

    customer = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "MonthlyCharges": charges,
        "ContractType": contract,
        "InternetService": internet,
        "TechSupport": tech_support
    }])

    probability = model.predict_proba(customer)[0][1]

    if probability < 0.40:
        risk = "Low"
    elif probability < 0.70:
        risk = "Medium"
    else:
        risk = "High"

    st.metric("Churn Probability", f"{probability:.1%}")
    st.progress(float(probability))
    st.write("Risk Level:", risk)
