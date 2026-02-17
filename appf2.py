import streamlit as st
import pandas as pd
import pickle
from neuralprophet import NeuralProphet
import matplotlib.pyplot as plt

# Load models from pickle
@st.cache_resource
def load_models():
    with open("trained_models (1).pkl", "rb") as f:
        return pickle.load(f)

# Load future regressors data
@st.cache_data
def load_future_data():
    return pd.read_csv("future_data.csv")

def predict_land_price(model, city_df):
    # Drop unexpected columns
    city_df = city_df.drop(columns=[col for col in ['City'] if col in city_df.columns])

    # Add dummy 'y' if missing (required by NeuralProphet)
    if 'y' not in city_df.columns:
        city_df['y'] = np.nan

    # Predict
    forecast = model.predict(city_df)
    forecast['ds'] = pd.to_datetime(forecast['ds'], unit='ns')
    return forecast


# Streamlit UI
st.title("Land Price Predictor")
st.write("Predict future land price based on GDP, Population, Groundwater etc.")

# Inputs
city_input = st.text_input("Enter City Name (e.g., Delhi)")
year_input = st.number_input("Enter Year (e.g., 2035)", min_value=2026, max_value=5050, step=1)

if city_input and year_input:
    models = load_models()
    future_data = load_future_data()

    city = city_input.strip()

    if city not in models:
        st.error(f"Model not found for city: {city}")
    else:
        model = models[city]

        # Get relevant row for that city and year
        city_df = future_data[(future_data['City'] == city) & (future_data['ds'] == year_input)]

        if city_df.empty:
            st.error(f"No data found for {city} in {year_input}.")
        else:
            forecast = predict_land_price(model, city_df)

            # Extract predicted land price
            predicted_price = forecast['yhat1'].values[0]
            st.success(f" Predicted land price for {city} in {year_input}: ₹{predicted_price:,.2f} ")

            # Optional: Plot forecast for that city
            full_city_df = future_data[future_data['City'] == city].copy()
            full_forecast = predict_land_price(model, full_city_df)

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(full_forecast['ds'], full_forecast['yhat1'], label="Predicted")
            ax.axvline(x=year_input, color='red', linestyle='--', label="Selected Year")
            ax.set_title(f"Predicted Land Price for {city}")
            ax.set_xlabel("Year")
            ax.set_ylabel("Land Price (₹)")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
