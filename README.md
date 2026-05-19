# 🚕 Taxi Demand Multi-step Forecasting

This repository implements an end-to-end Machine Learning pipeline to predict hourly taxi ride demand. By transforming sequential driver-demand time series into a supervised regression framework, it enables predictive fleet repositioning and surge-pricing optimization.

The project evaluates two multi-step forecasting paradigms (**Recursive** and **Direct** strategies) using **Random Forest** and **XGBoost** ensemble algorithms, benchmarked against a statistical **ARIMA** baseline. An interactive **Streamlit** dashboard provides real-time model analysis, stationarity testing, feature importances, and forecast path simulations.

---

## 🛠️ Project Architecture

```text
AIML/
├── data/                    # Generated datasets (raw/clean time series)
├── models/                  # Saved serialised regression models (.joblib)
│   └── direct/              # Independent models for Direct forecasting
├── reports/
│   ├── figures/             # Saved performance and EDA plots
│   └── evaluation_summary.csv  # Final model error comparisons
├── src/                     # Modular production-grade Python scripts
│   ├── data_generation.py   # Simulates realistic NYC-style hourly demand
│   ├── eda_analysis.py      # Stationarity (ADF test) and correlation (ACF/PACF)
│   ├── feature_engineering.py# Converts time series to supervised format (lags, rolling)
│   ├── models.py            # Train-Test splits, model training loops, and ARIMA fits
│   ├── forecasting.py       # Logic for Direct & Recursive multi-step strategies
│   └── evaluation.py        # Calculates MAE, RMSE, MAPE and generates plots
├── app.py                   # Streamlit interactive visual dashboard
├── requirements.txt         # Project package dependencies
├── run.py                   # Orchestrator running the complete pipeline
└── README.md                # Project documentation and summary
```

---

## 🔬 Methodology & Feature Engineering

### 1. Supervised Learning Formulation
Time-series forecasting is converted to a supervised learning problem by utilizing previous observations to predict future horizons:
$$\hat{y}_{t+h} = f(\text{Features}_t)$$

### 2. Feature Set
* **Autoregressive Lags ($t-1$ to $t-24$):** Historical hourly demand values to capture temporal autocorrelation.
* **Rolling Statistics (3h, 6h, 24h):** Rolling Mean and Standard Deviation to model short and medium trends without lookahead leakage.
* **Calendar Indicators:** Hour of the day, day of the week, weekend indicator, and a custom **rush hour peak** feature (identifying weekday commuter congestion).

### 3. Forecasting Strategies
* **Recursive Strategy:** Trains a single model to forecast the immediate next hour ($t+1$). To forecast further hours ($t+2 \dots t+12$), the model recursively shifts its previous predictions back into the lag variables.
* **Direct Strategy:** Trains twelve independent models—one for each specific future hour $t+h$—mapping features at time $t$ directly to target $t+h$.

---

## 📈 Results Summary

Averaged across 20 independent test forecasting windows on a 12-hour horizon, the ensembled modeling strategies achieved the following scores:

| Model Strategy | Average MAE | Average RMSE | Average MAPE (%) |
| :--- | :---: | :---: | :---: |
| **XGBoost Recursive** | **23.02** | **27.35** | **11.62%** |
| **Random Forest Recursive** | 23.78 | 28.73 | 11.93% |
| **XGBoost Direct** | 27.58 | 33.17 | 13.76% |
| **Random Forest Direct** | 28.23 | 34.00 | 13.96% |
| **ARIMA (2,1,1) Baseline** | 34.84 | 42.64 | 16.15% |

### Key Takeaways:
* **Recursive vs. Direct:** The **Recursive** strategy outperformed Direct forecasting. Recurse models update rolling means and standard deviations using their own predictions, letting the model trace continuous daily demand waveforms more effectively.
* **ML vs. Statistics:** Both XGBoost and Random Forest significantly outpaced the standard **ARIMA** baseline, benefiting heavily from non-linear modeling capabilities and calendar features (like rush hour and weekend indicators).

---

## 🚀 Setup & Execution

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Install Dependencies
Create a virtual environment and install the required packages:
```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Run the ML Pipeline
Execute the full orchestrator to generate data, run exploratory plots, train recursive and direct models, and save evaluation metrics:
```bash
python run.py
```

### 4. Run the Streamlit Dashboard
Launch the interactive visual dashboard to run scenario simulations, view correlations, and see live predictions:
```bash
streamlit run app.py
```
This will open the dashboard automatically in your default web browser (typically at `http://localhost:8501`).
