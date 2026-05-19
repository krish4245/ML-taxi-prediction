import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA

def train_test_split_time_series(df, train_ratio=0.8, val_ratio=0.1):
    """
    Splits DataFrame chronologically into train, validation, and test sets.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    return train_df, val_df, test_df

def get_features_and_target(df, target_col="demand"):
    """
    Separates features and targets from DataFrame.
    """
    # Exclude raw demand (current t+0) and target columns
    exclude_cols = [target_col] + [col for col in df.columns if "target_h_" in col]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df[target_col]
    return X, y

def train_recursive_models(train_df, val_df, model_dir="models"):
    """
    Trains models for the Recursive forecasting strategy (predicts t+1).
    Saves trained models to models/ directory.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    # 1. Prepare X, y
    X_train, y_train = get_features_and_target(train_df)
    X_val, y_val = get_features_and_target(val_df)
    
    print(f"Training Recursive models (X shape: {X_train.shape}, y shape: {y_train.shape})...")
    
    # 2. Train Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    joblib.dump(rf_model, os.path.join(model_dir, "rf_recursive.joblib"))
    
    # 3. Train XGBoost
    print("Training XGBoost...")
    xgb_model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1
    )
    # Fit with early stopping using validation set
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    joblib.dump(xgb_model, os.path.join(model_dir, "xgb_recursive.joblib"))
    
    print("Recursive models trained and saved successfully.")
    return rf_model, xgb_model

def train_direct_models(df_feat, train_ratio=0.8, val_ratio=0.1, max_horizon=12, model_dir="models"):
    """
    Trains separate models for each horizon h=1..max_horizon (Direct Strategy).
    Saves models to models/direct/ directory.
    """
    os.makedirs(os.path.join(model_dir, "direct"), exist_ok=True)
    
    # Generate direct targets
    from src.feature_engineering import prepare_direct_targets
    
    targets_df = prepare_direct_targets(df_feat, max_horizon=max_horizon)
    
    # Align features and targets
    # Drop rows that don't have targets due to shift (the last max_horizon rows)
    combined = pd.concat([df_feat, targets_df], axis=1).dropna()
    
    train_combined, val_combined, _ = train_test_split_time_series(combined, train_ratio, val_ratio)
    
    # Get feature columns (exclude targets)
    exclude_cols = [col for col in val_combined.columns if "target_h_" in col or col == "demand"]
    feature_cols = [col for col in val_combined.columns if col not in exclude_cols]
    
    print(f"Training Direct models up to horizon {max_horizon}...")
    
    for h in range(1, max_horizon + 1):
        target_col = f"target_h_{h}"
        
        X_train = train_combined[feature_cols]
        y_train = train_combined[target_col]
        
        X_val = val_combined[feature_cols]
        y_val = val_combined[target_col]
        
        # Train RF for horizon h
        rf_h = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
        rf_h.fit(X_train, y_train)
        joblib.dump(rf_h, os.path.join(model_dir, "direct", f"rf_direct_h{h}.joblib"))
        
        # Train XGB for horizon h
        xgb_h = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=-1)
        xgb_h.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        joblib.dump(xgb_h, os.path.join(model_dir, "direct", f"xgb_direct_h{h}.joblib"))
        
        if h % 3 == 0 or h == max_horizon:
            print(f"   Completed training direct models for horizon {h}/{max_horizon}")
            
    print("Direct models trained and saved successfully.")

def train_arima_baseline(series, test_len, order=(2, 1, 2)):
    """
    Fits ARIMA model on the historical series and forecasts the test period.
    Note: ARIMA requires fitting on raw sequential time series.
    """
    print(f"Fitting ARIMA{order} baseline model...")
    # Split series
    train_series = series.iloc[:-test_len]
    
    # Fit ARIMA
    model = ARIMA(train_series, order=order)
    model_fit = model.fit()
    
    # Forecast
    forecast = model_fit.forecast(steps=test_len)
    return forecast, model_fit

if __name__ == "__main__":
    csv_path = "data/taxi_demand.csv"
    if not os.path.exists(csv_path):
        print("Run data generation first.")
    else:
        from src.feature_engineering import create_features
        df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp")
        df_feat = create_features(df)
        
        train_df, val_df, test_df = train_test_split_time_series(df_feat)
        train_recursive_models(train_df, val_df)
        train_direct_models(df_feat, max_horizon=6) # test with small horizon for speed
