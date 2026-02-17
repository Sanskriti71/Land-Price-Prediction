import streamlit as st
import pandas as pd
import pickle
from neuralprophet import NeuralProphet
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

# Load models from pickle
@st.cache_resource
def load_models():
    try:
        with open("trained_models (1).pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("trained_models (1).pkl not found in workspace.")
        return {}
    except Exception as e:
        st.error(f"Failed to load models: {e}")
        return {}

# Load future regressors data
@st.cache_data
def load_future_data():
    df = pd.read_csv("future_data.csv")
    # Normalize `ds` to a proper datetime in year format (NeuralProphet expects datetimes)
    # Accept numeric years or year strings
    df['ds'] = pd.to_numeric(df['ds'], errors='coerce')
    df = df.dropna(subset=['ds'])
    # Convert year (int) -> string year -> datetime at year start
    df['ds'] = pd.to_datetime(df['ds'].astype(int).astype(str), format='%Y', errors='coerce')
    df = df.dropna(subset=['ds'])
    return df

def predict_land_price(model, city_df):
    # Drop unexpected columns
    city_df = city_df.drop(columns=[col for col in ['City'] if col in city_df.columns])

    # Add dummy 'y' if missing (required by NeuralProphet)
    if 'y' not in city_df.columns:
        city_df['y'] = np.nan

    # Ensure ds is datetime
    if not pd.api.types.is_datetime64_any_dtype(city_df['ds']):
        city_df['ds'] = pd.to_datetime(city_df['ds'].astype(str), format='%Y', errors='coerce')

    # Drop invalid dates
    city_df = city_df.dropna(subset=['ds'])

    forecast = model.predict(city_df)
    return forecast


# Streamlit UI — improved layout
st.set_page_config(page_title="Land Price Predictor", layout="wide")
st.title("Land Price Predictor")
st.write("Predict future land price based on GDP, Population, Groundwater etc.")

# Load models and data early to populate controls
models = load_models()
future_data = load_future_data()

# Sidebar controls
with st.sidebar:
    st.header("Input")
    # City selector (populate from model keys if available)
    model_cities = sorted(list(models.keys())) if isinstance(models, dict) else []
    city_input = st.selectbox("Select City", options=[""] + model_cities)

    # Year slider based on available future_data
    if not future_data.empty:
        min_year = int(future_data['ds'].dt.year.min())
        max_year = int(future_data['ds'].dt.year.max())
    else:
        min_year, max_year = 2026, 5050
    year_input = st.slider("Year", min_value=min_year, max_value=max_year, value=min_year)

    run_predict = st.button("Predict")

# Main area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Forecast")
    if run_predict:
        if not city_input:
            st.error("Please select a city.")
        elif not models:
            st.error("No trained models available. Make sure `trained_models (1).pkl` is present.")
        else:
            city = city_input.strip()
            # model key already exact from selectbox
            model = models.get(city)

            if model is None:
                st.error(f"Model not found for city: {city}")
            else:
                # Filter future_data for selected city and year
                year = int(year_input)
                city_df = future_data[(future_data['City'].str.lower() == city.lower()) & (future_data['ds'].dt.year == year)].copy()

                if city_df.empty:
                    st.error(f"No data found for {city} in {year}.")
                else:
                    with st.spinner("Running prediction..."):
                        forecast = predict_land_price(model, city_df)

                    # Extract predicted land price
                    pred = float(forecast['yhat1'].values[0])

                    st.metric(label=f"Predicted land price — {city} ({year})", value=f"₹{pred:,.2f} per sq meter")

                    # Generate multi-year forecast (10 years ahead) for better visualization
                    try:
                        future_years_list = list(range(year, year + 10))
                        future_forecast_data = []
                        
                        for future_yr in future_years_list:
                            fut_df = future_data[(future_data['City'].str.lower() == city.lower()) & (future_data['ds'].dt.year == future_yr)].copy()
                            if not fut_df.empty:
                                fut_forecast = predict_land_price(model, fut_df)
                                fut_pred = float(fut_forecast['yhat1'].values[0])
                                future_forecast_data.append({'Year': future_yr, 'Price': fut_pred})
                        
                        if future_forecast_data:
                            forecast_df = pd.DataFrame(future_forecast_data)
                            
                            # Create Plotly chart
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=forecast_df['Year'],
                                y=forecast_df['Price'],
                                mode='lines+markers',
                                name='Predicted Price',
                                line=dict(color='#FF6B35', width=3),
                                marker=dict(size=8),
                                hovertemplate='<b>Year: %{x}</b><br>Price: ₹%{y:,.0f}<extra></extra>'
                            ))
                            
                            fig.update_layout(
                                title=f'Land Price Forecast — {city}',
                                xaxis_title='Year',
                                yaxis_title='Predicted Land Price (₹)',
                                hovermode='x unified',
                                template='plotly_white',
                                height=400,
                                margin=dict(l=50, r=50, t=50, b=50),
                                yaxis=dict(tickformat=',.0f')
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning(f"No future data available for forecast period starting {year}.")
                    except Exception as e:
                        st.error(f"Chart generation failed: {e}")

with col2:
    st.subheader("Available Cities")
    if models:
        if model_cities:
            # Show all cities in a simple vertical list for clarity
            cities_md = "\n".join(f"- {c}" for c in model_cities)
            st.markdown(cities_md)
        else:
            st.write("No cities available.")
    else:
        st.warning("No models loaded.")

