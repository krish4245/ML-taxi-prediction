import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def calculate_metrics(y_true, y_pred):
    """
    Computes regression metrics for evaluation.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Avoid division by zero in MAPE
    non_zero = y_true != 0
    
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }

def plot_forecast_vs_actual(y_true, predictions_dict, title="Multi-step Demand Forecast Comparison", output_path="reports/figures/forecast_comparison.png"):
    """
    Plots historical actuals and multiple model forecast curves.
    
    Parameters:
    - y_true: pd.Series or np.array of actual values
    - predictions_dict: dict of {ModelName: forecast_array}
    - title: plot title
    - output_path: file path to save plot
    """
    plt.figure(figsize=(12, 6))
    
    # Reset index if pandas series to have a simple range for plotting
    if isinstance(y_true, pd.Series):
        x = y_true.index
        plt.plot(x, y_true.values, label="Actual Demand", color="black", linewidth=2.0)
    else:
        x = np.arange(len(y_true))
        plt.plot(x, y_true, label="Actual Demand", color="black", linewidth=2.0)
        
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, (name, pred) in enumerate(predictions_dict.items()):
        color = colors[i % len(colors)]
        if isinstance(y_true, pd.Series):
            plt.plot(x, pred, label=name, linestyle="--", marker="o", markersize=4, color=color, alpha=0.85)
        else:
            plt.plot(x, pred, label=name, linestyle="--", marker="o", markersize=4, color=color, alpha=0.85)
            
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Time Horizon / Timestamp", fontsize=12)
    plt.ylabel("Taxi Demand", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Comparison plot saved to {output_path}")

if __name__ == "__main__":
    print("Evaluation library loaded successfully.")
