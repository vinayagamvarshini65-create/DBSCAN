import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import pairwise_distances

# Set page config
st.set_page_config(page_title="Wine Clustering Predictor", layout="centered")

# Title
st.title("🍷 Wine Cluster Predictor")
st.markdown("Enter the chemical properties of the wine below to determine its cluster using the trained DBSCAN model.")

# --- 1. LOAD DATA AND MODELS ---
@st.cache_resource
def load_resources():
    # Load dataset to get training reference points
    df = pd.read_csv("wine_clustering_data.csv")
    scaler = joblib.load("scaler_wine.pkl")
    model = joblib.load("dbscan_wine_model.pkl")
    
    # Preprocess training data
    X_train_scaled = scaler.transform(df)
    
    return df, X_train_scaled, scaler, model

try:
    df, X_train_scaled, scaler, model = load_resources()
except FileNotFoundError:
    st.error("Missing files! Please ensure the CSV, scaler.pkl, and model.pkl are in the folder.")
    st.stop()

# --- 2. SIDEBAR INPUTS ---
st.sidebar.header("Input Wine Features")

def user_input_features():
    inputs = {}
    for col in df.columns:
        # Create a slider for every column in the dataset
        inputs[col] = st.sidebar.slider(
            label=col.replace('_', ' ').title(),
            min_value=float(df[col].min()),
            max_value=float(df[col].max()),
            value=float(df[col].mean())
        )
    return pd.DataFrame(inputs, index=[0])

input_df = user_input_features()

# Display input summary
st.subheader("Selected Parameters")
st.dataframe(input_df)

# --- 3. PREDICTION LOGIC ---
def predict_dbscan(db_model, X_train_scaled, new_point_scaled):
    # Check if the model actually found core samples
    if len(db_model.core_sample_indices_) == 0:
        return -1

    # Extract core points and their corresponding labels
    core_points = X_train_scaled[db_model.core_sample_indices_]
    core_labels = db_model.labels_[db_model.core_sample_indices_]
    
    # Calculate distance from the new input to all known core points
    distances = pairwise_distances(new_point_scaled, core_points)
    
    # Find the closest core point
    min_dist_idx = np.argmin(distances)
    min_dist = distances[0][min_dist_idx]
    
    # If the distance is within 'eps', it belongs to that core point's cluster
    if min_dist <= db_model.eps:
        return core_labels[min_dist_idx]
    else:
        return -1 # Label for Noise/Outlier

# --- 4. EXECUTION ---
if st.button("Predict Cluster"):
    # Scale user input
    input_scaled = scaler.transform(input_df)
    
    # Run prediction
    result = predict_dbscan(model, X_train_scaled, input_scaled)
    
    st.divider()
    if result == -1:
        st.error("### Result: Noise / Outlier")
        st.info("This wine sample does not fit into any established clusters based on the current model density settings.")
    else:
        st.success(f"### Result: Cluster {result}")
        st.balloons()