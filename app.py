from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"


st.title("Food Delivery Time Prediction")
st.write("Enter the order details to predict delivery time in minutes.")

distance_km = st.number_input(
    "Distance (km)",
    min_value=0.5,
    max_value=15.0,
    value=5.0,
    step=0.5,
)
traffic_level = st.selectbox(
    "Traffic Level",
    ["Low", "Medium", "High"],
)
weather = st.selectbox(
    "Weather",
    ["Clear", "Rainy", "Foggy", "Windy"],
)
preparation_time_min = st.number_input(
    "Food Preparation Time (minutes)",
    min_value=5,
    max_value=30,
    value=15,
    step=1,
)
order_hour = st.number_input(
    "Order Hour (24-hour format)",
    min_value=8,
    max_value=23,
    value=19,
    step=1,
)
courier_experience_years = st.number_input(
    "Courier Experience (years)",
    min_value=0,
    max_value=10,
    value=3,
    step=1,
)

if st.button("Predict Delivery Time"):
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run train_model.py first.")
    else:
        model = joblib.load(MODEL_PATH)
        input_data = pd.DataFrame(
            [
                {
                    "distance_km": distance_km,
                    "preparation_time_min": preparation_time_min,
                    "order_hour": order_hour,
                    "courier_experience_years": courier_experience_years,
                    "traffic_level": traffic_level,
                    "weather": weather,
                }
            ]
        )
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Delivery Time: {prediction:.2f} minutes")
