import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

@st.cache_resource
def load_models():
    wildfire_model = joblib.load("wildfire.pkl")
    wildfire_scaler = joblib.load("scaler.pkl")
    earthquake_model = joblib.load("earthquake.pkl")
    earthquake_scaler = joblib.load("scaler2.pkl")
    flood_model = joblib.load("flood.pkl")
    flood_scaler = joblib.load("scaler1.pkl")
    return wildfire_model, wildfire_scaler, earthquake_model, earthquake_scaler, flood_model, flood_scaler

def wildfire_prediction(model, scaler):
    st.header("Wildfire Severity Prediction & Resource Allocation")
    if st.button("Predict Wildfire Severity"):
        user_input = np.array([[39.96, 31.80, 18.07, 0.49, 72.99, 0.5, 100.0, 1.0, 0.8]])
        user_input_scaled = scaler.transform(user_input)
        prediction = model.predict(user_input_scaled)[0]

        severity_texts = [
            "Low severity: Minimal intervention needed.",
            "Medium severity: Moderate intervention required.",
            "High severity: Deploy extensive resources.",
            "Severe: Full-scale emergency response needed. Evacuate affected areas immediately."
        ]

        st.write(f"Predicted Severity: {severity_texts[int(prediction)]}")

def earthquake_prediction(model, scaler):
    st.header("Earthquake Severity Prediction & Resource Allocation")
    if st.button("Predict Earthquake Severity"):
        user_input = np.array([[37.77, -122.42, 10.0, 5.0, 5.0, 1000.0, 5.0, 2.0, 0.7]])
        user_input_scaled = scaler.transform(user_input)
        prediction_prob = model.predict_proba(user_input_scaled)[0][1]
        
        severity_level = "Low"
        if prediction_prob > 0.6:
            severity_level = "Severe"
        elif prediction_prob > 0.3:
            severity_level = "High"
        elif prediction_prob > 0.1:
            severity_level = "Moderate"
        
        st.write(f"Predicted Earthquake Severity: {severity_level}")

def flood_resource_allocation(model, scaler):
    st.header("Flood Severity Prediction & Resource Allocation")
    if st.button("Predict Flood Severity"):
        user_input = np.array([[80.0, 30.0, 10.0, 200.0, 5.0, 3.0, 2.5, 0.9, 0.6]])
        user_input_scaled = scaler.transform(user_input)
        prediction = model.predict(user_input_scaled)[0]

        severity_texts = [
            "Low severity: Minimal intervention needed.",
            "Medium severity: Moderate intervention required.",
            "High severity: Deploy extensive resources.",
            "Severe: Full-scale emergency response needed. Evacuate affected areas immediately."
        ]

        st.write(f"Predicted Severity: {severity_texts[int(prediction)]}")

def main():
    st.title("Disaster Severity Prediction & Resource Allocation System")
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Choose the model", ["Wildfire Prediction", "Earthquake Prediction", "Flood Resource Allocation"])

    wildfire_model, wildfire_scaler, earthquake_model, earthquake_scaler, flood_model, flood_scaler = load_models()

    if app_mode == "Wildfire Prediction":
        wildfire_prediction(wildfire_model, wildfire_scaler)
    elif app_mode == "Earthquake Prediction":
        earthquake_prediction(earthquake_model, earthquake_scaler)
    elif app_mode == "Flood Resource Allocation":
        flood_resource_allocation(flood_model, flood_scaler)

if __name__ == "__main__":
    main()
