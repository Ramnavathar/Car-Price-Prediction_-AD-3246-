import streamlit as st
import pandas as pd
import joblib

MODEL_PATH = "car_price_model.pkl"
DATA_URL = "https://raw.githubusercontent.com/pujarisurakshashankar/car-market-trend-analysis/main/data/CarDekho_Dataset.csv"

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_category_options():
    # Use the same dataset as the training notebook so dropdown values match.
    data = pd.read_csv(DATA_URL)
    columns = ["Fuel_Type", "Transmission", "Owner", "Seller_Type"]
    return {col: sorted(data[col].dropna().unique().tolist()) for col in columns}

st.title("🚗 Car Price Prediction")
st.write("Estimate the selling price of a used car using your trained Linear Regression model.")
st.caption("The prediction is an estimate, not a guaranteed market price.")

try:
    model = load_model()
    options = load_category_options()
except Exception as exc:
    st.error("The model or category dataset could not be loaded. Check that car_price_model.pkl is in the GitHub repository and that the dataset URL is accessible.")
    st.exception(exc)
    st.stop()

st.subheader("Enter car details")
col1, col2 = st.columns(2)
with col1:
    car_age = st.number_input("Car age (years)", min_value=0, max_value=60, value=5, step=1)
    kms_driven = st.number_input("Kilometers driven", min_value=0, value=50000, step=1000)
    present_price = st.number_input("Present/showroom price (Lakhs)", min_value=0.01, value=8.0, step=0.1)
with col2:
    fuel_type = st.selectbox("Fuel type", options["Fuel_Type"])
    transmission = st.selectbox("Transmission", options["Transmission"])
    owner = st.selectbox("Previous owners", options["Owner"])
    seller_type = st.selectbox("Seller type", options["Seller_Type"])

if st.button("Predict car price", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        "Car_Age": car_age,
        "Kms_Driven": kms_driven,
        "Present_Price": present_price,
        "Fuel_Type": fuel_type,
        "Transmission": transmission,
        "Owner": owner,
        "Seller_Type": seller_type
    }])

    try:
        predicted_lakhs = float(model.predict(input_data)[0])
        predicted_rupees = max(0.0, predicted_lakhs * 100000)
        st.success("Prediction completed")
        st.metric("Estimated selling price", f"₹{predicted_rupees:,.0f}")
        st.caption(f"Model output: {predicted_lakhs:.2f} Lakhs")
    except Exception as exc:
        st.error("Prediction failed. Check that the saved model was trained with the same input columns.")
        st.exception(exc)

with st.expander("About this model"):
    st.write("The app uses the preprocessing and Linear Regression pipeline trained in the supplied Google Colab notebook. Numerical inputs are Car_Age, Kms_Driven and Present_Price; categorical inputs are Fuel_Type, Transmission, Owner and Seller_Type.")
