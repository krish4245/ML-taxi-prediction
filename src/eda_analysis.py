import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def run_stationarity_test(series):
    """
    Performs the Augmented Dickey-Fuller (ADF) test to verify time series stationarity.
    """
    print("\n--- Performing Augmented Dickey-Fuller (ADF) Test ---")
    result = adfuller(series.dropna())
    
    adf_statistic = result[0]
    p_value = result[1]
    critical_values = result[4]
    
    print(f"ADF Statistic: {adf_statistic:.6f}")
    print(f"p-value: {p_value:.6f}")
    print("Critical Values:")
    for key, val in critical_values.items():
        print(f"   {key}: {val:.6f}")
        
    is_stationary = p_value < 0.05
    if is_stationary:
        print("Result: Reject the null hypothesis. The series is stationary.")
    else:
        print("Result: Fail to reject the null hypothesis. The series is non-stationary.")
        
    return {
        "adf_statistic": adf_statistic,
        "p_value": p_value,
        "critical_values": critical_values,
        "is_stationary": is_stationary
    }

def generate_acf_pacf_plots(series, lags=48, output_dir="reports/figures"):
    """
    Generates and saves ACF and PACF plots.
    """
    print(f"\nGenerating ACF and PACF plots (lags={lags})...")
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot ACF
    plot_acf(series.dropna(), lags=lags, ax=axes[0])
    axes[0].set_title("Autocorrelation Function (ACF)")
    axes[0].grid(True, alpha=0.3)
    
    # Plot PACF
    plot_pacf(series.dropna(), lags=lags, ax=axes[1], method="yw")
    axes[1].set_title("Partial Autocorrelation Function (PACF)")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    acf_path = os.path.join(output_dir, "acf_pacf.png")
    plt.savefig(acf_path, dpi=300)
    plt.close()
    
    print(f"ACF and PACF plots successfully saved to {acf_path}")
    return acf_path

if __name__ == "__main__":
    csv_path = "data/taxi_demand.csv"
    if not os.path.exists(csv_path):
        print(f"Data file {csv_path} not found. Please run src/data_generation.py first.")
    else:
        df = pd.read_csv(csv_path, parse_dates=["timestamp"], index_col="timestamp")
        
        run_stationarity_test(df["demand"])
        generate_acf_pacf_plots(df["demand"])
