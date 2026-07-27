import streamlit as st
import joblib
import numpy as np

# Load Model and Scaler
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Customer Churn Prediction")
st.write("Enter Customer Details")

# Input Fields
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)

gender = st.selectbox("Gender", ["Female", "Male"])

age = st.number_input("Age", min_value=18, max_value=100, value=35)

tenure = st.number_input("Tenure", min_value=0, max_value=10, value=5)

balance = st.number_input("Balance", value=50000.0)

products = st.number_input("Number of Products", min_value=1, max_value=4, value=1)

credit_card = st.selectbox("Has Credit Card", [0, 1])

active = st.selectbox("Is Active Member", [0, 1])

salary = st.number_input("Estimated Salary", value=50000.0)

geography = st.selectbox("Geography", ["France", "Germany", "Spain"])

# Encoding
gender = 1 if gender == "Male" else 0

geo_germany = 1 if geography == "Germany" else 0
geo_spain = 1 if geography == "Spain" else 0

# Prediction
if st.button("Predict"):
    
    data = np.array([[credit_score,
                      gender,
                      age,
                      tenure,
                      balance,
                      products,
                      credit_card,
                      active,
                      salary,
                      geo_germany,
                      geo_spain]])

    data = scaler.transform(data)
    prediction = model.predict(data)
    prob = model.predict_proba(data)

    stay = prob[0][0] * 100
    churn = prob[0][1] * 100

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to Churn")
        st.write(f"Churn Probability: {churn:.2f}%")
    else:
        st.success("✅ Customer is likely to Stay")
        st.write(f"Stay Probability: {stay:.2f}%")




