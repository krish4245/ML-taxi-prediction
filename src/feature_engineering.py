import pandas as pd
import numpy as np

def create_features(df, max_lag=24, rolling_windows=[3, 6, 24]):
    """
    Creates feature set for supervised time-series forecasting.
    Includes lags, rolling statistics, and calendar attributes.
    """
    df = df.copy()
    
    # Target value (t+0 is current demand)
    # We will define the forecasting targets separately depending on the strategy (direct/recursive).
    # Here we create features based on historical values (<= t).
    
    # 1. Lag features: demand from t-1 to t-max_lag
    for lag in range(1, max_lag + 1):
        df[f"demand_lag_{lag}"] = df["demand"].shift(lag)
        
    # 2. Rolling stats (applied to lag_1 to avoid leakage of t+0 when forecasting)
    # When forecasting t+1, we only know up to t. So the "current" lag is lag_1 relative to t+1.
    for window in rolling_windows:
        df[f"demand_roll_mean_{window}h"] = df["demand_lag_1"].rolling(window=window).mean()
        df[f"demand_roll_std_{window}h"] = df["demand_lag_1"].rolling(window=window).std()
        
    # 3. Calendar Features
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    
    # Rush Hour Peak: Weekday 7-9 AM or 5-7 PM (17-19)
    df["is_rush_hour"] = (((df["hour"].between(7, 9)) | (df["hour"].between(17, 19))) & (df["is_weekend"] == 0)).astype(int)
    
    # Drop rows with NaN (due to shifting/rolling)
    df_clean = df.dropna()
    
    return df_clean

def prepare_direct_targets(df, max_horizon=24):
    """
    Prepares target columns for Direct forecasting.
    For each horizon h in 1..max_horizon, target_h = demand(t + h - 1) relative to features created up to t.
    Wait, let's keep it simple: target_h is the demand at time t + h.
    So at time t, we want to predict demand at t+1, t+2, ..., t+h.
    target_h = demand shifted by -h.
    """
    df = df.copy()
    targets = {}
    for h in range(1, max_horizon + 1):
        targets[f"target_h_{h}"] = df["demand"].shift(-h)
    
    targets_df = pd.DataFrame(targets, index=df.index)
    return targets_df

if __name__ == "__main__":
    import os
    csv_path = "data/taxi_demand.csv"
    if not os.path.exists(csv_path):
        print(f"Data file {csv_path} not found. Please run src/data_generation.py first.")
    else:
        df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp")
        df_feat = create_features(df)
        print("Feature engineered dataset shape:", df_feat.shape)
        print("\nColumns created:")
        print([col for col in df_feat.columns if "lag" in col or "roll" in col or "hour" in col or "week" in col][:15])
        
        # Test targets
        targets_df = prepare_direct_targets(df_feat, max_horizon=6)
        print("\nDirect targets shape:", targets_df.shape)
        print(targets_df.head(3))
