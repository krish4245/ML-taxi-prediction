# 🚕 The Ultimate AI/ML Developer Interview Handbook
## Project: Multi-Step NYC Taxi Demand Forecasting

This handbook is designed to prepare you for any technical question or architectural discussion during interviews. It breaks down the math, code structure, decisions, and terminology of your project in a structured, professional format.

---

## 📐 Project Architecture at a Glance

The following diagram illustrates how raw sequential time-series data is transformed into a tabular format, trained on multi-step strategies, and rendered in the interactive dashboard:

```mermaid
graph TD
    A[Raw Date & Demand Series] --> B[Data Generation: Rush Peaks & Noise]
    B --> C[ADF Test & ACF/PACF Analysis]
    C --> D[Feature Engineering: Lags & Rolling Mean/Std]
    D --> E[Chronological Split: 80% Train / 10% Val / 10% Test]
    E --> F1[Recursive Strategy: 1 Model Refeeds Predictions]
    E --> F2[Direct Strategy: 12 Models Predict Individual Horizons]
    E --> F3[ARIMA baseline: Classical Time-Series Projection]
    F1 --> G[Validation: MAE, RMSE, MAPE Comparisons]
    F2 --> G
    F3 --> G
    G --> H1[Streamlit Analytics Dashboard]
    G --> H2[3D Isometric Web Map Visualizer]
```

---

## 📊 Core Dataset & Feature Reference

Recruiters love to drill down on **Features**. This table lists every feature in your model, its mathematical definition, and why it is included:

| Feature Name | Type | Mathematical/Logical Formula | Why it is used |
| :--- | :--- | :--- | :--- |
| **`demand_lag_1` to `24`** | Autoregressive (Lag) | $y_{t-h}$ for $h \in [1, 24]$ | Captures repeating daily cycles. Lag 24 tells the model what passenger traffic was exactly this time yesterday. |
| **`demand_roll_mean_3h`** | Rolling Average | $\frac{1}{3} \sum_{i=1}^{3} y_{t-i}$ | Captures immediate short-term trend (e.g. is traffic rising or falling right now?). |
| **`demand_roll_std_3h`** | Rolling Volatility | $\sqrt{\frac{1}{2} \sum_{i=1}^{3} (y_{t-i} - \mu)^2}$ | Measures sudden volatility or spikes in the last few hours. |
| **`hour`** | Calendar Attribute | Integer: $[0, 23]$ | Helps trees split traffic patterns based on the time of day. |
| **`day_of_week`** | Calendar Attribute | Integer: $[0, 6]$ (0 = Mon, 6 = Sun) | Teaches the model that weekends have different peak timings than weekdays. |
| **`is_weekend`** | Categorical Flag | $1$ if `day_of_week` $\geq 5$, else $0$ | Isolates Friday and Saturday late-night spikes. |
| **`is_rush_hour`** | Custom Logic | $1$ if weekday and hour in $[7-9]$ or $[17-19]$, else $0$ | Flags rush-hour commuter windows for fast training convergence. |

---

## 🧠 Deep Dive: Recursive vs. Direct Forecasting

If asked: **"How did your model predict 12 hours ahead?"**, explain this exact breakdown:

### 1. Recursive Forecasting (Iterative)
* **How it works:** 
  1. Train **one single model** ($M$) to predict the next hour ($t+1$).
  2. Estimate $\hat{y}_{t+1} = M(X_t)$.
  3. Slide the window: Drop the oldest lag (`demand_lag_24`), shift all other lags down by 1, and insert $\hat{y}_{t+1}$ as the new `demand_lag_1`.
  4. Recalculate rolling features using $\hat{y}_{t+1}$.
  5. Predict $t+2$ using the updated features: $\hat{y}_{t+2} = M(X_{t+1})$.
  6. Repeat this process up to $t+12$.
* **Key Interview Talking Point:** *"Recursive models are computationally efficient to train because you only fit a single model. However, they suffer from **error accumulation**—if the prediction at $t+1$ is off, that error is fed directly into the features for $t+2$, compounding over the 12-hour path."*

### 2. Direct Forecasting (Parallel)
* **How it works:**
  1. Train **12 separate independent models** ($M_1, M_2, \dots, M_{12}$).
  2. Model 1 is trained to predict $t+1$ using features known at $t$.
  3. Model 2 is trained to predict $t+2$ using features known at $t$.
  4. At inference time, you feed the initial features at time $t$ to all 12 models simultaneously to get a 12-hour vector.
* **Key Interview Talking Point:** *"Direct forecasting avoids error compounding because each horizon is modeled independently. However, it is computationally expensive (requires training $H$ times more models) and fails to capture physical dependencies between consecutive steps."*

---

## 📈 Classical Time-Series vs. Machine Learning

### What is ARIMA?
**ARIMA** stands for **A**uto**R**egressive **I**ntegrated **M**oving **A**verage. It is defined by three parameters: **(p, d, q)**:
* **p (AutoRegressive part):** How many past steps (lags) the model looks at (e.g. ARIMA(2,1,1) uses the last 2 hours).
* **d (Differencing degree):** How many times we subtract the previous value from the current value to make the series stationary (stable).
* **q (Moving Average part):** How many past prediction errors the model looks at to smooth out noise.

### Why Machine Learning Wins Here
* **ARIMA's Limitation:** It is univariate. It only knows the historical trend of passenger numbers. It has no concept of features or context. If Monday morning at 8:00 AM has high demand, ARIMA only guesses it is high if the last few hours were also high. It doesn't know it is "Monday" or "8:00 AM".
* **XGBoost's Advantage:** It is a non-linear tree model that handles tabular inputs. It easily splits data based on rules: *If (Hour == 8) and (is_weekend == 0) and (last_hour_demand > 100) -> Predict high demand.*

---

## 🛠️ Key MLOps & Diagnostic Terms

Be prepared to define these terms in your interviews:

### 1. Augmented Dickey-Fuller (ADF) Test
* **Definition:** A statistical test to check if a time series is **stationary** (meaning its mean and variance do not change over time).
* **Why it matters:** Standard ML models assume the future distribution matches the past. If the data drifts to infinity, the model fails. A p-value **$< 0.05$** rejects the null hypothesis of non-stationarity, meaning your data is stable and safe to model.

### 2. Data Leakage (Lookahead Bias)
* **Definition:** When information from the future (the target we want to predict) accidentally slips into the training features.
* **How you prevented it:**
  1. **Chronological Splitting:** We split data linearly in time (Train $\rightarrow$ Validation $\rightarrow$ Test). We did not use random shuffling (`train_test_split(shuffle=True)`), which would allow the model to learn from tomorrow's records to predict today.
  2. **Shifted Rolling Statistics:** When calculating the 3-hour rolling average, we applied it to `demand_lag_1` (which represents values up to time $t$), rather than `demand` (which is $t+0$, the current target).

### 3. Early Stopping (Regularization)
* **Definition:** Stopping model training when the validation loss stops improving, even if training loss continues to decrease.
* **How you implemented it:** We fed the validation set into XGBoost (`eval_set=[(X_val, y_val)]`). Once the validation error stopped decreasing for several iterations, training stopped, preventing the model from overfitting to the training set.

---

## 🎨 3D Isometric Web App Architecture
If the interviewer asks: **"How did you build the 3D map visualizer?"**

* **The Core Technology:** Built as a serverless frontend webpage utilizing HTML5, CSS3, and JavaScript. It does not require a bulky server backend and can be hosted directly on Github Pages.
* **3D Perspective Engine:** The 3D effect is created entirely in CSS using 3D transform layers:
  ```css
  .isometric-map {
      transform: rotateX(60deg) rotateZ(-45deg);
      transform-style: preserve-3d;
  }
  ```
* **Extruding 3D Columns:** Each zone (Manhattan, Brooklyn, etc.) contains two column containers. A column is created by positioning three faces in 3D space (`front`, `side`, and `top`) using `transform: translateZ()` and `rotateY()`.
* **Smooth Animations:** We use **Anime.js** to dynamically modify the heights of the columns as the timeline moves. Anime.js handles the mathematical easing curves to ensure the columns rise and fall smoothly like a physical wave.

---

## 🚀 Mock Interview Questions & Perfect Responses

### Interviewer: "Your model has a 10.6% MAPE. How would you improve this in production?"
**Your Response:**
> *"There are three main strategies I would execute to improve accuracy. First, I would engineer **cyclical time features** using Sine and Cosine transforms on the 'hour' and 'day of week' variables, which represents time as a continuous circle rather than discrete steps. Second, I would add **external features** like real-time weather data (rain/snow significantly increases taxi demand) and public transit schedules or subway outage alerts. Finally, I would implement an **ensemble stack**, combining our XGBoost model with a deep learning LSTM or a neural network like Temporal Fusion Transformers (TFT) to capture complex temporal interactions."*

### Interviewer: "Why did you choose MAPE instead of just relying on RMSE?"
**Your Response:**
> *"RMSE is highly sensitive to outliers because it squares the error terms. While this is helpful to penalize large errors, it doesn't give a clear business sense of accuracy. MAPE (Mean Absolute Percentage Error) is scale-independent and expresses the error as a percentage. Saying 'our model is off by 10.6% on average' is much more intuitive for business stakeholders than saying 'our RMSE is 25.2'."*
