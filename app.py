import streamlit as st
import joblib
import pandas as pd

pipe = joblib.load("best_pipeline.pkl")

st.title("Insurance Charges Prediction")
st.write("Enter the details below to predict insurance charges:")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
        children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)

    with col2:
        bloodpressure = st.number_input("Blood Pressure", min_value=0, max_value=300, value=120)
        gender = st.selectbox("Gender", options=["Male", "Female"])
        diabetic = st.selectbox("Diabetic", options=["Yes", "No"])
        smoker = st.selectbox("Smoker", options=["Yes", "No"])
        region = st.selectbox("Region", options=["Northeast", "Northwest", "Southeast", "Southwest"])

    submit_button = st.form_submit_button("Predict")

if submit_button:
    input_data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "bmi": [bmi],
        "bloodpressure": [bloodpressure],
        "diabetic": [diabetic],
        "children": [children],
        "smoker": [smoker],
        "region": [region],
    })

    prediction = pipe.predict(input_data)[0]
    st.success(f"Predicted Insurance Charges: ${prediction:.2f}")
