import os
import joblib
import pandas as pd
import numpy as np

def forecast_recursive(model, initial_features, timestamps, max_horizon=12, rolling_windows=[3, 6, 24]):
    """
    Implements Recursive forecasting strategy.
    Predicts t+1, updates lags/rolling features, and feeds predictions back to forecast t+2, t+3, etc.
    
    Parameters:
    - model: Trained recursive regressor (RF or XGB).
    - initial_features: pd.Series or 1-row DataFrame containing features at time t.
    - timestamps: list of pd.Timestamp of length max_horizon (timestamps for t+1, t+2, ..., t+max_horizon).
    - max_horizon: Number of steps to forecast.
    """
    predictions = []
    
    # Work with a copy of the features
    current_features = initial_features.copy()
    if isinstance(current_features, pd.DataFrame):
        current_features = current_features.iloc[0]
        
    feature_names = current_features.index.tolist()
    
    # We will maintain a historical queue of demands to update lags easily
    # The current lags in the initial features are: demand_lag_1, demand_lag_2, ...
    # We load them into a list where historical_lags[0] = demand_lag_1, historical_lags[1] = demand_lag_2, etc.
    # So historical_lags represents [t, t-1, t-2, t-3, ...]
    max_lag = len([col for col in feature_names if "demand_lag_" in col])
    historical_lags = [current_features[f"demand_lag_{i}"] for i in range(1, max_lag + 1)]
    
    for step in range(max_horizon):
        # 1. Predict next step
        # Convert current_features to DataFrame with correct column names for sklearn/xgboost
        feat_df = pd.DataFrame([current_features])
        if hasattr(model, "feature_names_in_"):
            feat_df = feat_df[list(model.feature_names_in_)]
        pred = model.predict(feat_df)[0]
        
        # Clip prediction to be positive
        pred = max(0, pred)
        predictions.append(pred)
        
        if step == max_horizon - 1:
            break # No need to update features for the next step since we reached the end
            
        # 2. Update lags for the next step (step + 1)
        # Shift lags: new lag 1 is the prediction we just made.
        # The list historical_lags becomes: [pred, historical_lags[0], historical_lags[1], ...]
        historical_lags = [pred] + historical_lags[:-1]
        
        for i in range(1, max_lag + 1):
            current_features[f"demand_lag_{i}"] = historical_lags[i-1]
            
        # 3. Update rolling features
        # The rolling window applies to historical_lags (which starts with lag 1, i.e., historical_lags[0])
        # lag 1 is the value at t (or prediction at t+1, t+2...)
        for window in rolling_windows:
            window_vals = historical_lags[:window]
            current_features[f"demand_roll_mean_{window}h"] = np.mean(window_vals)
            current_features[f"demand_roll_std_{window}h"] = np.std(window_vals) if len(window_vals) > 1 else 0.0
            
        # 4. Update calendar features based on the next timestamp
        next_time = timestamps[step + 1]
        current_features["hour"] = next_time.hour
        current_features["day_of_week"] = next_time.dayofweek
        current_features["is_weekend"] = 1 if next_time.dayofweek in [5, 6] else 0
        current_features["is_rush_hour"] = 1 if (((next_time.hour in [7, 8, 9, 17, 18, 19])) and (next_time.dayofweek not in [5, 6])) else 0
        
    return predictions

def forecast_direct(model_dir, initial_features, max_horizon=12, model_type="rf"):
    """
    Implements Direct forecasting strategy.
    Uses separate models trained for each horizon h=1..max_horizon.
    
    Parameters:
    - model_dir: Path to directory containing trained models (e.g. models/direct/).
    - initial_features: pd.Series or 1-row DataFrame of features at time t.
    - max_horizon: Number of horizons to predict.
    - model_type: 'rf' or 'xgb'.
    """
    predictions = []
    
    # Ensure features are in 2D DataFrame shape
    feat_df = pd.DataFrame([initial_features]) if isinstance(initial_features, pd.Series) else initial_features.copy()
    
    for h in range(1, max_horizon + 1):
        model_name = f"{model_type}_direct_h{h}.joblib"
        model_path = os.path.join(model_dir, "direct", model_name)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model for horizon {h} not found at {model_path}. Did you train it?")
            
        model = joblib.load(model_path)
        feat_df_filtered = feat_df
        if hasattr(model, "feature_names_in_"):
            feat_df_filtered = feat_df[list(model.feature_names_in_)]
        pred = model.predict(feat_df_filtered)[0]
        pred = max(0, pred)
        predictions.append(pred)
        
    return predictions

if __name__ == "__main__":
    # Test simple load and run check
    print("Forecasting library loaded successfully.")
