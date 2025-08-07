
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# Sidebar with branding
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/4320/4320337.png", width=150)
st.sidebar.title("📋 Input Customer Information")

# Title and subtitle
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Use this interactive dashboard to predict customer churn based on key attributes and visualize important patterns.")

# Load trained model
with open("churn_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load model columns
with open("model_columns.pkl", "rb") as f:
    model_columns = pickle.load(f)

# Sidebar input fields
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1])
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.number_input("Monthly Charges", min_value=0.0, max_value=500.0, value=70.0)
total_charges = st.sidebar.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=1000.0)

contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment_method = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
])
internet_service = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# Prepare input for prediction
input_data = pd.DataFrame({
    'gender': [gender],
    'SeniorCitizen': [senior_citizen],
    'tenure': [tenure],
    'MonthlyCharges': [monthly_charges],
    'TotalCharges': [total_charges],
    'Contract': [contract],
    'PaymentMethod': [payment_method],
    'InternetService': [internet_service]
})

input_data = pd.get_dummies(input_data)
for col in model_columns:
    if col not in input_data.columns:
        input_data[col] = 0
input_data = input_data[model_columns]

# Predict button
if st.sidebar.button("🔍 Predict Churn"):
    prediction = model.predict(input_data)[0]
    st.subheader("Prediction Result:")
    if prediction == 0:
        st.success("✅ The customer is **NOT** likely to churn.")
    else:
        st.error("⚠️ The customer is **LIKELY** to churn.")

# Load data for visualizations
try:
    example_data = pd.read_csv("Data_of_churan.csv")
    st.subheader("📈 Data Visualizations")

    # Churn distribution by Contract
    st.markdown("### 🧾 Churn by Contract Type")
    fig, ax = plt.subplots()
    sns.countplot(data=example_data, x='Contract', hue='Churn', ax=ax)
    st.pyplot(fig)

    # Correlation heatmap
    st.markdown("### 🔥 Correlation Heatmap (Numerical Features)")
    fig2, ax2 = plt.subplots()
    corr = example_data[['tenure', 'MonthlyCharges', 'TotalCharges']].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax2)
    st.pyplot(fig2)
except Exception as e:
    st.warning(f"⚠️ Data file not found or error in loading data: {e}")

st.markdown("Made with ❤️ using **Streamlit**")
