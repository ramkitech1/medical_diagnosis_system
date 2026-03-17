import streamlit as st
from src.predict import predict

st.title("Medical Diagnosis System")

age = st.number_input("Age")
sex = st.selectbox("Sex", [0, 1])
cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
bp = st.number_input("Blood Pressure")
chol = st.number_input("Cholesterol")
hr = st.number_input("Heart Rate")

if st.button("Predict"):
    
    result = predict([age, sex, cp, bp, chol, hr])
    
    st.success(f"Prediction: {result}")