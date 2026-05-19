import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Ensure the root directory is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.feature_engineering import create_features
from src.forecasting import forecast_recursive, forecast_direct
from src.models import train_arima_baseline

# Set Streamlit Page Config
st.set_page_config(
    page_title="Taxi Demand Forecaster Dashboard",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a stunning premium UI/UX (Glassmorphism & Neon Cyan/Blue Accents)
st.markdown("""
<style>
    /* Main App Background */
    .stApp {
        background-color: #0b0c10;
        color: #c5c6c7;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Top Header Accent */
    .stMarkdown h1 {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem !important;
        margin-bottom: 0.5rem;
    }
    
    .stMarkdown h2, .stMarkdown h3 {
        color: #66fcf1;
        font-weight: 600;
        margin-top: 1rem;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1f2833;
        border-right: 1px solid rgba(102, 252, 241, 0.2);
    }
    
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2 {
        color: #66fcf1;
    }
    
    /* Glassmorphic Metrics Card */
    div[data-testid="stMetric"] {
        background: rgba(31, 40, 51, 0.45);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(102, 252, 241, 0.2);
        border-left: 5px solid #66fcf1;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: all 0.3s ease;
    }
    
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: rgba(102, 252, 241, 0.6);
        box-shadow: 0 8px 32px 0 rgba(102, 252, 241, 0.15);
    }
    
    div[data-testid="stMetric"] label {
        color: #8b949e !important;
        font-weight: 500;
        text-transform: uppercase;
        font-size: 0.8rem;
        letter-spacing: 1px;
    }
    
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #66fcf1 !important;
        font-weight: 800;
        font-size: 2rem;
    }
    
    /* Streamlit Dialogs & Notifications */
    .stAlert {
        background-color: rgba(31, 40, 51, 0.6) !important;
        border: 1px solid rgba(102, 252, 241, 0.3) !important;
        color: #c5c6c7 !important;
        border-radius: 10px;
    }
    
    /* Dropdown and inputs styling */
    .stSelectbox div[data-baseweb="select"] {
        background-color: #1f2833 !important;
        border: 1px solid rgba(102, 252, 241, 0.2) !important;
        border-radius: 8px;
        color: #ffffff !important;
    }
    
    /* DataFrame/Table container styling */
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(102, 252, 241, 0.2) !important;
        border-radius: 8px;
        background-color: #11141a;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to style Matplotlib figures to match theme
def style_plt(fig, ax):
    fig.patch.set_facecolor('#0b0c10')
    ax.set_facecolor('#11141a')
    ax.tick_params(colors='#c5c6c7', labelsize=10)
    ax.xaxis.label.set_color('#c5c6c7')
    ax.yaxis.label.set_color('#c5c6c7')
    ax.title.set_color('#66fcf1')
    ax.spines['bottom'].set_color('#1f2833')
    ax.spines['top'].set_color('#1f2833')
    ax.spines['left'].set_color('#1f2833')
    ax.spines['right'].set_color('#1f2833')
    ax.grid(True, color='#1f2833', linestyle=':', alpha=0.6)

# Cache data loading
@st.cache_data
def load_data():
    df = pd.read_csv("data/taxi_demand.csv", parse_dates=["timestamp"], index_col="timestamp")
    df_feat = create_features(df)
    return df, df_feat

@st.cache_resource
def load_recursive_models():
    rf_model = joblib.load("models/rf_recursive.joblib")
    xgb_model = joblib.load("models/xgb_recursive.joblib")
    return rf_model, xgb_model

# Page Header
st.title("🚕 Smart Taxi Demand Predictor")
st.write("Welcome! This interactive dashboard shows how computers can predict future passenger demand. By anticipating where passengers will need rides, taxi operators can position their fleets beforehand to increase bookings and reduce waiting times.")

# Check files exist
if not os.path.exists("data/taxi_demand.csv") or not os.path.exists("models/rf_recursive.joblib"):
    st.error("Missing data files or models! Please run the pipeline script `python run.py` in your terminal first to train the models.")
    st.stop()

# Load datasets and models
df, df_feat = load_data()
rf_rec, xgb_rec = load_recursive_models()

# Sidebar Navigation
st.sidebar.title("📌 Menu")
page = st.sidebar.radio("Navigate to:", ["Project Introduction", "Explore Traffic Patterns", "Model Accuracy Comparison", "Interactive Forecast Simulator"])

# Translate raw feature names to human-readable names for plots
feature_translation = {
    "demand_lag_1": "Traffic 1 Hour Ago (Lag 1)",
    "demand_lag_2": "Traffic 2 Hours Ago (Lag 2)",
    "demand_lag_3": "Traffic 3 Hours Ago (Lag 3)",
    "demand_lag_24": "Traffic 24 Hours Ago (Lag 24)",
    "demand_roll_mean_3h": "Average Traffic (Last 3 Hours)",
    "demand_roll_mean_6h": "Average Traffic (Last 6 Hours)",
    "demand_roll_mean_24h": "Average Traffic (Last 24 Hours)",
    "demand_roll_std_3h": "Traffic Variation (Last 3 Hours)",
    "hour": "Hour of Day (0-23)",
    "day_of_week": "Day of Week (0-6)",
    "is_weekend": "Is Weekend? (Yes=1, No=0)",
    "is_rush_hour": "Is Weekday Rush Hour? (Yes=1, No=0)"
}

if page == "Project Introduction":
    st.header("📋 Project Goals & Simple Concept")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("What is this project?")
        st.write("""
        Think of taxi ride demand like waves at a beach. Passenger traffic rises and falls in regular patterns: it spikes during morning and evening rush hours, rises on Friday/Saturday nights, and drops in the middle of the night.
        
        This project takes a history of rides and converts it into a structured table. We then train artificial intelligence models to learn these patterns, allowing them to look up to 12 hours ahead.
        """)
        
        st.subheader("How we teach the computer (Supervised Learning)")
        st.write("""
        Instead of treating the data as just a list of dates, we translate it into specific clues:
        * **Lags (Past Echoes):** The passenger volume from 1 hour ago, 2 hours ago, or exactly this time yesterday.
        * **Recent Averages (Rolling Averages):** The average traffic over the last 3 hours, 6 hours, or 24 hours.
        * **Time Clues (Calendar):** What hour is it? What day of the week is it? Is it a rush hour or a weekend?
        """)
    with col2:
        st.subheader("Traffic Seasonality Reference")
        # Plot a preview of a week of data
        week_df = df.iloc[:168]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(week_df.index, week_df["demand"], color="#66fcf1", linewidth=2)
        ax.set_title("Typical 7-Day Taxi Demand Waveform (Spikes during work hours & weekend nights)")
        ax.set_xlabel("Time of Week")
        ax.set_ylabel("Number of Rides")
        style_plt(fig, ax)
        st.pyplot(fig)
        
    st.divider()
    st.subheader("The Guessing Strategies Compared")
    st.markdown("""
    * **Step-by-Step guessing (Recursive Strategy)**: The model predicts the next 1 hour. It then uses this prediction as a 'fake fact' to update its memory and predict the next hour, continuing step-by-step for 12 hours.
    * **Direct guessing (Direct Strategy)**: We train 12 different models. One model is trained only to predict 1 hour ahead, another model is trained only to predict 2 hours ahead, and so on.
    * **Simple math benchmark (ARIMA Baseline)**: A classic math formula that extends historical averages forward. It is blind to time clues like whether it is Monday morning or Sunday night.
    """)

elif page == "Explore Traffic Patterns":
    st.header("📊 Explore Traffic Patterns (Exploratory Data Analysis)")
    
    st.subheader("Interactive Traffic Graph")
    st.info("💡 Use the inputs below to select a range of dates. Look for the daily rush hour double-spikes and weekend night bumps!")
    
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date:", value=pd.to_datetime("2025-01-01"))
    with col2:
        end_date = st.date_input("End Date:", value=pd.to_datetime("2025-01-14"))
    
    filtered_df = df.loc[str(start_date):str(end_date)]
    
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(filtered_df.index, filtered_df["demand"], color="#4facfe", linewidth=2)
    ax.set_title(f"Passenger Demand from {start_date} to {end_date}")
    ax.set_xlabel("Date & Time")
    ax.set_ylabel("Rides per Hour")
    style_plt(fig, ax)
    st.pyplot(fig)
    
    st.divider()
    
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Is the traffic pattern stable? (Stationarity Check)")
        st.write("""
        To make accurate predictions, the general range of our traffic data shouldn't drift to infinity. A mathematical test called **ADF (Augmented Dickey-Fuller) Test** verifies this stability.
        """)
        # ADF Test preview
        from statsmodels.tsa.stattools import adfuller
        adf_res = adfuller(df["demand"].iloc[:800])
        
        st.metric(label="Stability Confidence Score (p-value)", value=f"{adf_res[1]:.4f}")
        
        if adf_res[1] < 0.05:
            st.success("✔️ Confirmed stable! The data moves in consistent seasonal boundaries. This is optimal for machine learning.")
        else:
            st.warning("⚠️ Non-stable data. We might need mathematical differencing.")
            
    with col4:
        st.subheader("Autocorrelation (ACF & PACF plots)")
        st.write("""
        * **ACF (Correlation Echoes):** The chart (available in report folder) confirms a major correlation spike every 24 hours. What happens at 8 AM yesterday is highly related to 8 AM today.
        * **PACF (Direct Correlations):** Shows that after stripping out intermediate hours, the last 1-2 hours have the strongest direct influence on the current hour.
        """)
        if os.path.exists("reports/figures/acf_pacf.png"):
            st.image("reports/figures/acf_pacf.png", caption="ACF & PACF Correlation Plots", use_container_width=True)

elif page == "Model Accuracy Comparison":
    st.header("🎯 How accurate are the models?")
    st.write("We tested the models over 20 different 12-hour forecasting windows. Below is how far off their predictions were on average.")
    
    if os.path.exists("reports/evaluation_summary.csv"):
        summary_df = pd.read_csv("reports/evaluation_summary.csv")
        
        # Rename columns to be beginner friendly
        display_df = summary_df.copy()
        display_df.columns = ["Model Strategy", "Average Off-by Rides (MAE)", "Average Off-by Rides (RMSE - penalizes big errors)", "Average Error Percentage (MAPE)"]
        
        st.dataframe(display_df.style.highlight_min(axis=0, subset=display_df.columns[1:], color="#0d4f4d"))
        
        st.subheader("Model Comparison by Error Percentage (Lower is better)")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.barplot(x="Model Strategy", y="Average Error Percentage (MAPE)", data=display_df, palette="GnBu_d", ax=ax)
        ax.set_ylabel("Average Error (%)")
        ax.set_xlabel("Predictive Model")
        style_plt(fig, ax)
        plt.tight_layout()
        st.pyplot(fig)
        
        st.info("💡 **Key Takeaway:** The XGBoost Recursive model wins with an error rate of only **11.62%**. Both Machine Learning models easily defeat the ARIMA statistical model because ARIMA is blind to rush hour and weekend calendar indicators.")
        
    else:
        st.info("Run `python run.py` first to generate evaluation files.")
        
    st.divider()
    st.subheader("Top 10 Factors Influencing Predictions")
    
    # Calculate feature importances
    importances = rf_rec.feature_importances_
    features = [col for col in df_feat.columns if col != "demand" and not col.startswith("target_h_")]
    
    # Translate features to human readable
    translated_features = [feature_translation.get(f, f) for f in features]
    
    feat_imp = pd.DataFrame({"Clue/Factor": translated_features, "Importance Score": importances}).sort_values(by="Importance Score", ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(x="Importance Score", y="Clue/Factor", data=feat_imp, palette="viridis", ax=ax)
    ax.set_title("Which clues the model checks most to make its guess:")
    style_plt(fig, ax)
    plt.tight_layout()
    st.pyplot(fig)

elif page == "Interactive Forecast Simulator":
    st.header("🔮 Interactive Forecast Simulator")
    st.write("Select a date and time from the testing dataset. The models will run a 12-hour simulation of predicted demand and compare it to the actual outcomes.")
    
    # Select testing data indices
    test_start_idx = int(len(df_feat) * 0.9)
    test_dates = df_feat.index[test_start_idx : -13]
    
    selected_time = st.selectbox("Choose a specific day and time to test:", test_dates)
    
    idx = df_feat.index.get_loc(selected_time)
    initial_features = df_feat.iloc[idx]
    
    max_horizon = 12
    forecast_timestamps = df_feat.index[idx : idx + max_horizon]
    y_true = df_feat["demand"].iloc[idx : idx + max_horizon].values
    
    # Compute forecasts
    rf_rec_pred = forecast_recursive(rf_rec, initial_features, forecast_timestamps, max_horizon=max_horizon)
    xgb_rec_pred = forecast_recursive(xgb_rec, initial_features, forecast_timestamps, max_horizon=max_horizon)
    
    try:
        rf_dir_pred = forecast_direct("models", initial_features, max_horizon=max_horizon, model_type="rf")
        xgb_dir_pred = forecast_direct("models", initial_features, max_horizon=max_horizon, model_type="xgb")
    except Exception as e:
        rf_dir_pred = None
        xgb_dir_pred = None
        
    # ARIMA model
    history_series = df["demand"].loc[:selected_time]
    arima_pred, _ = train_arima_baseline(history_series, test_len=max_horizon, order=(2, 1, 1))
    
    # Metrics columns
    st.subheader("Predictions Accuracy on Selected Window")
    
    # Calculate MAPEs
    xgb_mape = np.mean(np.abs((y_true - xgb_rec_pred) / y_true)) * 100
    arima_mape = np.mean(np.abs((y_true - arima_pred.values) / y_true)) * 100
    
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("XGBoost Error rate (Lower is better)", f"{xgb_mape:.2f}%")
    m_col2.metric("ARIMA Baseline Error rate", f"{arima_mape:.2f}%")
    
    # Plot forecast comparison
    fig, ax = plt.subplots(figsize=(12, 5))
    x_steps = [f"+{h} Hour" for h in range(1, max_horizon + 1)]
    
    ax.plot(x_steps, y_true, label="Actual Rides", color="#ffffff", linewidth=3, marker="o")
    ax.plot(x_steps, xgb_rec_pred, label="XGBoost Prediction", color="#00f2fe", linestyle="--", marker="s")
    ax.plot(x_steps, rf_rec_pred, label="Random Forest Prediction", color="#ff7f0e", linestyle="--", marker="^")
    
    if rf_dir_pred is not None:
        ax.plot(x_steps, rf_dir_pred, label="Random Forest (Direct Strategy)", color="#2ca02c", linestyle=":", marker="d")
        ax.plot(x_steps, xgb_dir_pred, label="XGBoost (Direct Strategy)", color="#d62728", linestyle=":", marker="x")
        
    ax.plot(x_steps, arima_pred.values, label="ARIMA Prediction (Baseline)", color="#8c564b", linestyle="-.", marker="v")
    
    ax.set_title(f"12-Hour Forecast vs Real Traffic Wave starting {selected_time}")
    ax.set_xlabel("Hours Into Future")
    ax.set_ylabel("Rides per Hour")
    ax.legend(facecolor='#11141a', edgecolor='#1f2833', labelcolor='#c5c6c7')
    style_plt(fig, ax)
    
    st.pyplot(fig)
