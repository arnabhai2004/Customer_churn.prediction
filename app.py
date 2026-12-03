import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")

# Website title
st.title("Customer Churn Prediction")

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

    # Create customer data
    customer = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "MonthlyCharges": charges,
        "ContractType": contract,
        "InternetService": internet,
        "TechSupport": tech_support
    }])

    # Predict probability
    probability = model.predict_proba(customer)[0][1]

    # Risk calculation
    if probability < 0.40:
        risk = "Low"
    elif probability < 0.70:
        risk = "Medium"
    else:
        risk = "High"

    # Show result
    st.metric("Churn Probability", f"{probability:.1%}")

    st.progress(float(probability))

    st.write("Risk Level:", risk)

