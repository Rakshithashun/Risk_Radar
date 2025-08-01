import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from PIL import Image

# Load and cache models
@st.cache_resource
def load_models():
    wildfire_model = joblib.load("wildfire.pkl")
    wildfire_scaler = joblib.load("scaler.pkl")
    earthquake_model = joblib.load("earthquake.pkl")
    earthquake_scaler = joblib.load("scaler2.pkl")
    disaster_model = joblib.load("flood.pkl")  # Ensure this file is correctly located
    disaster_scaler = joblib.load("scaler1.pkl")
    return wildfire_model, wildfire_scaler, earthquake_model, earthquake_scaler, disaster_model, disaster_scaler

# UI Customization
st.set_page_config(page_title="Disaster Prediction", page_icon="🔥", layout="wide")
st.sidebar.image("logo.png", use_column_width=True)  # Optional logo if available
st.markdown("""
    <style>
        .main {background-color: #f4f4f4;}
        .stButton>button {background-color: #ff4b4b; color: white; font-size: 18px; border-radius: 10px;}
        .stButton>button:hover {background-color: #ff2020;}
    </style>
    """, unsafe_allow_html=True)

# Prediction Functions
def wildfire_prediction(model, scaler):
    st.subheader("🔥 Wildfire Severity Prediction")
    col1, col2 = st.columns(2)
    with col1:
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=39.96)
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=31.80)
        wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=50.0, value=18.07)
    with col2:
        drought_index = st.number_input("Drought Index", min_value=0.0, max_value=1.0, value=0.49)
        vegetation_density = st.number_input("Vegetation Density (%)", min_value=0.0, max_value=100.0, value=72.99)
    
    if st.button("Predict Wildfire Severity"):
        user_input = np.array([[humidity, temperature, wind_speed, drought_index, vegetation_density]])
        user_input_scaled = scaler.transform(user_input)
        prediction = model.predict(user_input_scaled)[0]
        severity_texts = ["Low", "Medium", "High", "Severe"]
        st.success(f"Predicted Severity: {severity_texts[prediction]}")

def earthquake_prediction(model, scaler):
    st.subheader("🌍 Earthquake Prediction")
    col1, col2 = st.columns(2)
    with col1:
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=37.77)
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=-122.42)
    with col2:
        depth = st.number_input("Depth (km)", min_value=0.0, max_value=1000.0, value=10.0)
        magnitude = st.number_input("Magnitude", min_value=0.0, max_value=10.0, value=5.0)
        epicenter = st.number_input("Epicenter Distance (km)", min_value=0.0, max_value=500.0, value=5.0)
    
    if st.button("Predict Earthquake Probability"):
        user_input = np.array([[latitude, longitude, depth, magnitude, epicenter]])
        user_input_scaled = scaler.transform(user_input)
        prediction_prob = model.predict_proba(user_input_scaled)[0][1]
        st.success(f"Predicted Probability: {prediction_prob:.2f}")

def disaster_resource_allocation(model, scaler):
    st.subheader("🚨 Disaster Resource Allocation")
    col1, col2 = st.columns(2)
    with col1:
        elevation = st.number_input("Elevation (m)", min_value=0.0, value=5.0)
        soil_type = st.selectbox("Soil Type", ["Sandy", "Silty", "Loamy", "Clay"])
        vegetation_cover = st.number_input("Vegetation Cover (%)", min_value=0.0, max_value=100.0, value=5.0)
    with col2:
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=5.0)
        drainage_capacity = st.number_input("Drainage System Capacity (%)", min_value=0.0, max_value=100.0, value=5.0)
        water_logging = st.number_input("Water Logging Level (cm)", min_value=0.0, value=5.0)
    road_blockage = st.selectbox("Road Blockage Severity", ["Severe", "High", "Moderate", "Low"])
    
    soil_encoder = LabelEncoder()
    road_encoder = LabelEncoder()
    soil_encoded = soil_encoder.fit_transform([soil_type])[0]
    road_encoded = road_encoder.fit_transform([road_blockage])[0]
    
    if st.button("Allocate Resources"):
        user_input = np.array([[elevation, soil_encoded, vegetation_cover, rainfall, drainage_capacity, water_logging, road_encoded]])
        user_input_scaled = scaler.transform(user_input)
        prediction = model.predict(user_input_scaled)[0]
        
        resource_allocation = {
            "Medical Aid (units)": max(1, int(prediction * 100)),
            "Food & Water (tons)": max(1, int(prediction * 50)),
            "Rescue Teams (count)": max(1, int(prediction * 10)),
            "Shelters Required (count)": max(1, int(prediction * 5))
        }
        
        st.success("Allocated Resources:")
        for resource, amount in resource_allocation.items():
            st.write(f"✔ {resource}: {amount}")

# Main Function
def main():
    st.title("🌎 Disaster Prediction & Resource Allocation")
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.radio("Choose a Model", ["Wildfire Prediction", "Earthquake Prediction", "Disaster Resource Allocation"])
    
    models = load_models()
    if app_mode == "Wildfire Prediction":
        wildfire_prediction(models[0], models[1])
    elif app_mode == "Earthquake Prediction":
        earthquake_prediction(models[2], models[3])
    elif app_mode == "Disaster Resource Allocation":
        disaster_resource_allocation(models[4], models[5])

if __name__ == "__main__":
    main()
