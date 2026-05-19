<div align="center">

# 🚕 NYC Taxi Demand Predictor

### *Predicting where passengers will need rides — before they need them.*

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.6%2B-orange?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2Zy8+&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-red?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

## 💡 What Problem Does This Solve?

Ride-hailing platforms (Uber, Lyft) lose revenue every minute that driver supply lags behind passenger demand. Surge pricing is **reactive** — customers drop off and go to competitors.

> **This project predicts taxi demand 12 hours in advance across 5 NYC zones, allowing fleet operators to reposition drivers *before* demand spikes occur.**

---

## 🗺️ How the Project Works — End to End

Here is the complete workflow, from raw numbers to interactive predictions:

```mermaid
flowchart TD
    A(["📅 Step 1: Generate 1-Year of\nHourly Taxi Data\n(NYC Rush Patterns + Noise)"])
    B(["🔬 Step 2: Diagnose the Data\n(ADF Stationarity Test)\n(ACF & PACF Correlation Plots)"])
    C(["⚙️ Step 3: Engineer Features\n• Lag-1 to Lag-24 ← past demand\n• Rolling Mean 3h / 6h / 24h\n• Calendar: Hour, Weekend, Rush Hour"])
    D(["✂️ Step 4: Chronological Split\n80% Train → 10% Validation → 10% Test\n(No random shuffle = no data leakage)"])

    E1(["🌲 Random Forest\nRecursive"])
    E2(["⚡ XGBoost\nRecursive ← WINNER"])
    E3(["🌲 Random Forest\nDirect x12"])
    E4(["⚡ XGBoost\nDirect x12"])
    E5(["📐 ARIMA (2,1,1)\nBaseline"])

    F(["📊 Step 6: Evaluate on 20 Test Windows\nMAE · RMSE · MAPE"])
    G1(["🖥️ Streamlit Analytics Dashboard"])
    G2(["🗺️ 3D Isometric City Map\n(Anime.js Visualizer)"])

    A --> B --> C --> D
    D --> E1 & E2 & E3 & E4 & E5
    E1 & E2 & E3 & E4 & E5 --> F
    F --> G1 & G2
```

---

## 📐 The Two Forecasting Strategies Compared

| | Recursive Strategy | Direct Strategy |
| :--- | :--- | :--- |
| **How many models?** | 1 model only | 12 separate models |
| **Prediction method** | Feeds own predictions back as new input | Each model predicts its own fixed horizon |
| **Rolling updates?** | ✅ Yes — window shifts dynamically | ❌ No — static snapshot at time t |
| **Error compounding?** | ⚠️ Errors can accumulate over steps | ✅ Each step is independent |
| **Training speed** | ⚡ Fast (1 model) | 🐢 Slow (12 models) |
| **Winner here?** | ✅ **YES — lower MAPE** | ❌ |

---

## 📈 Model Results Summary

Averaged across **20 independent 12-hour test windows**:

| Model Strategy | Avg MAE | Avg RMSE | Avg MAPE (%) |
| :--- | :---: | :---: | :---: |
| 🥇 **XGBoost Recursive** | **20.19** | **25.21** | **10.62%** |
| 🥈 Random Forest Recursive | 20.96 | 25.94 | 11.00% |
| 🥉 XGBoost Direct | 25.12 | 30.52 | 13.17% |
| Random Forest Direct | 25.08 | 30.88 | 13.20% |
| 📐 ARIMA Baseline | 31.69 | 38.97 | 15.79% |

> **Why XGBoost Recursive won:** It updates rolling averages dynamically at each step, allowing the model to trace continuous rush-hour waveforms. ARIMA has no concept of "time of day" or "is it a weekday?" — it is blind to context.

---

## 🔧 Feature Engineering Cheat Sheet

The raw timestamp column is transformed into these model inputs:

```
demand_lag_1  ← rides exactly 1 hour ago
demand_lag_2  ← rides exactly 2 hours ago
...
demand_lag_24 ← rides exactly this time yesterday
demand_roll_mean_3h  ← average of last 3 hours
demand_roll_mean_6h  ← average of last 6 hours
demand_roll_mean_24h ← average of last 24 hours
demand_roll_std_3h   ← volatility (how spikey) last 3 hours
hour          ← 0 to 23 (time of day)
day_of_week   ← 0 (Mon) to 6 (Sun)
is_weekend    ← 1 if Sat/Sun, else 0
is_rush_hour  ← 1 if weekday 7–9 AM or 5–7 PM, else 0
```

---

## 📂 Repository Structure

```
ML-taxi-prediction/
│
├── 📂 src/                      ← Core ML modules
│   ├── data_generation.py       ← Generates realistic 1-year NYC demand data
│   ├── eda_analysis.py          ← ADF stationarity test + ACF/PACF plots
│   ├── feature_engineering.py   ← Lag, rolling mean, calendar feature creation
│   ├── models.py                ← RF, XGBoost, ARIMA training & splitting
│   ├── forecasting.py           ← Recursive and Direct multi-step loops
│   └── evaluation.py            ← MAE, RMSE, MAPE metrics + comparison plots
│
├── 📂 dashboard/                ← 3D Isometric Web Visualizer
│   ├── index.html               ← HTML layout (isometric NYC grid)
│   ├── style.css                ← CSS 3D transforms + neon glow aesthetics
│   ├── script.js                ← Anime.js animation engine
│   └── predictions.json        ← Real ML model outputs (3 scenarios × 12 hours)
│
├── 📂 reports/figures/          ← Saved output charts
│   ├── acf_pacf.png             ← Correlation analysis plots
│   └── test_forecast_comparison.png ← All 5 models vs actual demand
│
├── app.py                       ← Streamlit interactive dashboard
├── run.py                       ← Full pipeline orchestrator (run this first!)
├── requirements.txt             ← Python dependencies
├── project_guide.md             ← Beginner-friendly study guide
└── interview_handbook.md        ← Technical interview Q&A handbook
```

---

## 🚀 Quick Start — Run It in 4 Steps

```bash
# 1. Clone the repository
git clone https://github.com/krish4245/ML-taxi-prediction.git
cd ML-taxi-prediction

# 2. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Run the full ML pipeline (generates data, trains models, exports JSON)
python run.py
```

After `run.py` completes, you have two UIs to explore:

```bash
# Option A: Streamlit analytics dashboard (port 8501)
streamlit run app.py

# Option B: 3D Isometric City Map (port 8000)
python -m http.server 8000 --directory dashboard
# Then open: http://localhost:8000
```

---

## 🌐 Interactive 3D Dashboard

The `dashboard/` folder contains a standalone web app visualizing the ML model forecasts as animated **3D isometric city columns** over a 12-hour timeline:

- 🗺️ **5 NYC zones** — Manhattan, Brooklyn, Queens, JFK, LaGuardia
- 📊 **Side-by-side columns** — Predicted (cyan/neon) vs Actual (wireframe)
- ⏱️ **3 traffic scenarios** — Weekday Morning Rush, Weekend Night Out, Sunday Midday
- 🎬 **Anime.js animations** — Columns rise and fall smoothly as time progresses
- 📡 **Fully serverless** — No backend needed, works offline or on GitHub Pages

---

## 🧠 Skills Demonstrated

- ✅ Multi-step time-series forecasting (Recursive vs. Direct)
- ✅ Ensemble ML (Random Forest, XGBoost) with early stopping
- ✅ Statistical time-series diagnostics (ADF, ACF, PACF)
- ✅ Feature engineering without lookahead data leakage
- ✅ Chronological train/val/test splitting
- ✅ ARIMA baseline benchmarking
- ✅ Interactive Streamlit dashboard with glassmorphic design
- ✅ 3D CSS isometric map with Anime.js animation

---

<div align="center">

**Built with Python · XGBoost · Random Forest · ARIMA · Streamlit · Anime.js**

</div>
