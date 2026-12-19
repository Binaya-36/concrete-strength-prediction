import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Concrete Strength Predictor", page_icon="🏗️")
st.title("Concrete Compressive Strength Predictor")
st.write("Enter the concrete mixture measurements to estimate compressive strength.")

@st.cache_resource
def load_model():
    bundle = joblib.load("best_concrete_model.pkl")
    return bundle["model"]

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Run 03_model_comparison.py first.")
    st.stop()

with st.form("prediction_form"):
    cement = st.number_input("Cement (kg/m³)", min_value=0.0, value=300.0)
    slag = st.number_input("Blast Furnace Slag (kg/m³)", min_value=0.0, value=100.0)
    fly_ash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, value=0.0)
    water = st.number_input("Water (kg/m³)", min_value=0.0, value=180.0)
    superplasticizer = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, value=5.0)
    coarse = st.number_input("Coarse Aggregate (kg/m³)", min_value=0.0, value=1000.0)
    fine = st.number_input("Fine Aggregate (kg/m³)", min_value=0.0, value=700.0)
    age = st.number_input("Age (days)", min_value=1, value=28)
    submitted = st.form_submit_button("Predict strength")

if submitted:
    row = pd.DataFrame([{
        "Cement": cement,
        "Blast_Furnace_Slag": slag,
        "Fly_Ash": fly_ash,
        "Water": water,
        "Superplasticizer": superplasticizer,
        "Coarse_Aggregate": coarse,
        "Fine_Aggregate": fine,
        "Age": age
    }])
    prediction = float(model.predict(row)[0])
    st.success(f"Estimated compressive strength: {prediction:.2f} MPa")
    st.caption("This is a model estimate, not a certified engineering test result.")
