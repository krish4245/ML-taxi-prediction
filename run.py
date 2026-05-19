import os
import sys
import pandas as pd
import numpy as np
import joblib

# Ensure the root directory is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generation import generate_taxi_data
from src.eda_analysis import run_stationarity_test, generate_acf_pacf_plots
from src.feature_engineering import create_features
from src.models import train_test_split_time_series, train_recursive_models, train_direct_models, train_arima_baseline, get_features_and_target
from src.forecasting import forecast_recursive, forecast_direct
from src.evaluation import calculate_metrics, plot_forecast_vs_actual

def run_pipeline(max_horizon=12):
    print("==================================================")
    print("STARTING TAXI DEMAND PREDICTION ML PIPELINE")
    print("==================================================")
    
    # 1. Data Generation
    df = generate_taxi_data()
    
    # 2. EDA Analysis
    run_stationarity_test(df["demand"])
    generate_acf_pacf_plots(df["demand"], lags=48)
    
    # 3. Feature Engineering
    df_feat = create_features(df)
    print(f"Features created. Data shape: {df_feat.shape}")
    
    # 4. Train-Test Split (Chronological)
    train_df, val_df, test_df = train_test_split_time_series(df_feat, train_ratio=0.8, val_ratio=0.1)
    print(f"Split sizes: Train={train_df.shape[0]}, Val={val_df.shape[0]}, Test={test_df.shape[0]}")
    
    # 5. Train Models
    print("\n--- Training Models ---")
    rf_rec, xgb_rec = train_recursive_models(train_df, val_df)
    train_direct_models(df_feat, max_horizon=max_horizon)
    
    # 6. Evaluation on Test Set
    # We will pick a start window in the test set to evaluate multi-step forecasts.
    # To get a stable average, we'll evaluate 20 different sliding windows of size max_horizon from the test set.
    print(f"\n--- Running Multi-step Forecast Evaluation (Horizon={max_horizon}h) ---")
    
    # We pick 20 test points separated by 24 hours to avoid heavy overlap
    test_indices = list(range(0, len(test_df) - max_horizon, 24))[:20]
    
    all_metrics = {
        "RF_Recursive": [], "XGB_Recursive": [],
        "RF_Direct": [], "XGB_Direct": [],
        "ARIMA_Baseline": []
    }
    
    for idx in test_indices:
        # Get start index timestamp
        start_time = test_df.index[idx]
        
        # Actuals for the next max_horizon steps
        y_true = test_df["demand"].iloc[idx : idx + max_horizon].values
        
        # Initial features at time t (just before the forecast period)
        # Note: the features at index 'idx' are built using lags of demand <= t.
        # This matches the state we would have in real-time production.
        initial_features = test_df.iloc[idx]
        
        # Timestamps for the forecast window
        forecast_timestamps = test_df.index[idx : idx + max_horizon]
        
        # 1. RF Recursive
        rf_rec_pred = forecast_recursive(rf_rec, initial_features, forecast_timestamps, max_horizon=max_horizon)
        # 2. XGB Recursive
        xgb_rec_pred = forecast_recursive(xgb_rec, initial_features, forecast_timestamps, max_horizon=max_horizon)
        # 3. RF Direct
        rf_dir_pred = forecast_direct("models", initial_features, max_horizon=max_horizon, model_type="rf")
        # 4. XGB Direct
        xgb_dir_pred = forecast_direct("models", initial_features, max_horizon=max_horizon, model_type="xgb")
        
        # 5. ARIMA baseline: Needs to be fitted on raw series up to start_time
        # The history includes all training and validation data, plus test data up to current start_time
        history_series = df["demand"].loc[:start_time]
        # Fit ARIMA and forecast
        arima_pred, _ = train_arima_baseline(history_series, test_len=max_horizon, order=(2, 1, 1))
        
        # Calculate metrics for each
        all_metrics["RF_Recursive"].append(calculate_metrics(y_true, rf_rec_pred))
        all_metrics["XGB_Recursive"].append(calculate_metrics(y_true, xgb_rec_pred))
        all_metrics["RF_Direct"].append(calculate_metrics(y_true, rf_dir_pred))
        all_metrics["XGB_Direct"].append(calculate_metrics(y_true, xgb_dir_pred))
        all_metrics["ARIMA_Baseline"].append(calculate_metrics(y_true, arima_pred.values))
        
    # Aggregate metrics
    summary_data = []
    for model_name, metrics_list in all_metrics.items():
        avg_mae = np.mean([m["MAE"] for m in metrics_list])
        avg_rmse = np.mean([m["RMSE"] for m in metrics_list])
        avg_mape = np.mean([m["MAPE"] for m in metrics_list])
        summary_data.append({
            "Model Strategy": model_name,
            "Avg MAE": avg_mae,
            "Avg RMSE": avg_rmse,
            "Avg MAPE (%)": avg_mape
        })
        
    summary_df = pd.DataFrame(summary_data)
    print("\n==================================================")
    print("EVALUATION METRICS SUMMARY (Averaged over Test Windows)")
    print("==================================================")
    print(summary_df.to_string(index=False))
    print("==================================================")
    
    # Save summary metrics
    os.makedirs("reports", exist_ok=True)
    summary_df.to_csv("reports/evaluation_summary.csv", index=False)
    
    # Plot comparison for the VERY LAST window checked to visualize paths
    last_idx = test_indices[-1]
    y_true_last = test_df["demand"].iloc[last_idx : last_idx + max_horizon]
    last_features = test_df.iloc[last_idx]
    last_timestamps = test_df.index[last_idx : last_idx + max_horizon]
    
    # Generate predictions for plotting
    rf_rec_last = forecast_recursive(rf_rec, last_features, last_timestamps, max_horizon=max_horizon)
    xgb_rec_last = forecast_recursive(xgb_rec, last_features, last_timestamps, max_horizon=max_horizon)
    rf_dir_last = forecast_direct("models", last_features, max_horizon=max_horizon, model_type="rf")
    xgb_dir_last = forecast_direct("models", last_features, max_horizon=max_horizon, model_type="xgb")
    
    history_last = df["demand"].loc[:test_df.index[last_idx]]
    arima_last_pred, _ = train_arima_baseline(history_last, test_len=max_horizon, order=(2, 1, 1))
    
    plot_dict = {
        "RF Recursive": rf_rec_last,
        "XGB Recursive": xgb_rec_last,
        "RF Direct": rf_dir_last,
        "XGB Direct": xgb_dir_last,
        "ARIMA Baseline": arima_last_pred.values
    }
    
    plot_forecast_vs_actual(
        y_true_last,
        plot_dict,
        title=f"12-Hour Forecast Path Comparison (Starting: {test_df.index[last_idx]})",
        output_path="reports/figures/test_forecast_comparison.png"
    )
    
    # 7. Export Predictions JSON for 3D Isometric Map Visualizer
    print("\n--- Exporting predictions for 3D map visualizer ---")
    import json
    
    tuesdays = test_df.index[(test_df.index.dayofweek == 1) & (test_df.index.hour == 7)]
    fridays = test_df.index[(test_df.index.dayofweek == 4) & (test_df.index.hour == 18)]
    sundays = test_df.index[(test_df.index.dayofweek == 6) & (test_df.index.hour == 10)]
    
    scenarios_to_run = {}
    if len(tuesdays) > 0:
        scenarios_to_run["Weekday Morning Rush"] = tuesdays[0]
    if len(fridays) > 0:
        scenarios_to_run["Weekend Night Out"] = fridays[0]
    if len(sundays) > 0:
        scenarios_to_run["Sunday Midday"] = sundays[0]
        
    export_data = {}
    
    for scen_name, start_time in scenarios_to_run.items():
        idx = test_df.index.get_loc(start_time)
        
        y_true = test_df["demand"].iloc[idx : idx + max_horizon].values
        last_features = test_df.iloc[idx]
        last_timestamps = test_df.index[idx : idx + max_horizon]
        
        y_pred = forecast_recursive(xgb_rec, last_features, last_timestamps, max_horizon=max_horizon)
        
        steps = []
        for i in range(max_horizon):
            ts = last_timestamps[i]
            hour = ts.hour
            day = ts.dayofweek
            
            ratios = {
                "Manhattan": 0.55,
                "Brooklyn": 0.22,
                "Queens": 0.13,
                "JFK": 0.06,
                "LaGuardia": 0.04
            }
            
            if day in [4, 5] and (hour >= 21 or hour <= 2):
                ratios["Brooklyn"] += 0.08
                ratios["Manhattan"] -= 0.08
            elif day < 5 and (hour in [8, 9, 17, 18]):
                ratios["Manhattan"] += 0.10
                ratios["JFK"] -= 0.03
                ratios["LaGuardia"] -= 0.03
                ratios["Brooklyn"] -= 0.04
            elif hour in [12, 13, 14, 15, 19, 20]:
                ratios["JFK"] += 0.04
                ratios["LaGuardia"] += 0.02
                ratios["Manhattan"] -= 0.06
                
            tot_ratio = sum(ratios.values())
            ratios = {k: v / tot_ratio for k, v in ratios.items()}
            
            act_val = int(y_true[i])
            pred_val = int(round(y_pred[i]))
            
            actual_dist = {k: int(round(act_val * r)) for k, r in ratios.items()}
            pred_dist = {k: int(round(pred_val * r)) for k, r in ratios.items()}
            
            steps.append({
                "time": ts.strftime("%I:%M %p"),
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "actual": actual_dist,
                "predicted": pred_dist
            })
            
        export_data[scen_name] = steps
        
    os.makedirs("dashboard", exist_ok=True)
    with open("dashboard/predictions.json", "w") as f:
        json.dump(export_data, f, indent=2)
    print("Successfully exported dashboard/predictions.json")
    
    print("\nPipeline run complete. Figures saved to reports/figures/.")

if __name__ == "__main__":
    run_pipeline()
