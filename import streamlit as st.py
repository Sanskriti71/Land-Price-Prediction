import streamlit as st
import pandas as pd
import pickle
from neuralprophet import NeuralProphet
import matplotlib.pyplot as plt

# Load models from pickle
@st.cache_resource
def load_models():
    with open("trained_models.pkl", "rb") as f:
        return pickle.load(f)
