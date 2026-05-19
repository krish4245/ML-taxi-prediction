# 🚕 Taxi Demand Prediction: A-to-Z Study Guide

This document is your master guide to understanding the entire **Taxi Demand Prediction** project. It is written in simple, easy-to-understand language. Whether you are explaining this project to a recruiter, writing it on your resume, or preparing for an interview, this guide covers everything from start to finish.

---

## 🗺️ Project Map (What is this project?)
Imagine you run a taxi company like Uber or Lyft. If you have 100 passengers at the airport but all your drivers are downtown, passengers get angry, wait times increase, and they switch to a competitor. If you can predict **where and when** passengers will need rides, you can tell your drivers to drive there **before** the rush begins.

This project solves this problem. We take a history of taxi rides, extract patterns (lags, rolling averages, and calendar peaks), and train machine learning models (Random Forest, XGBoost) to predict demand for the next 12 hours.

---

## 📂 Step-by-Step Walkthrough

### Phase 1: Generating the Data (Where did the numbers come from?)
We simulated **1 year of hourly taxi demand data** (8,760 hours). Instead of generating random numbers, we modeled how real city traffic behaves:
* **Daily Peaks (Rush Hours):** High demand at 8:00 AM (people going to work) and 6:00 PM (people returning home). Low demand at 3:00 AM.
* **Weekly Patterns (Weekends):** Friday and Saturday nights have late-night peaks (10:00 PM to 2:00 AM) due to nightlife. Sunday mornings are generally quiet.
* **Yearly Trends:** We added a subtle growth factor to simulate the business expanding over the year, plus winter and autumn increases.
* **Noise:** Random fluctuations are added to make the data look realistic.

---

### Phase 2: Analyzing the Data (EDA)
Before training models, we analyze the patterns in the time-series:

#### 1. Stationarity (The ADF Test)
* **What is it?** A time-series is **stationary** if its average value, variance, and patterns remain stable over time. If a series drifts upward forever, models get confused because they see numbers they have never seen before.
* **ADF (Augmented Dickey-Fuller) Test:** This is a mathematical test. If the **p-value is less than 0.05**, it means the series is stable (stationary) and safe to feed into machine learning models.

#### 2. Autocorrelation (ACF & PACF)
* **ACF (Autocorrelation Function):** Tells us how much the current hour's demand correlates with past hours. For example, if ACF shows a huge spike at 24 hours, it means "what happened at 9:00 AM yesterday is highly related to what happens at 9:00 AM today." This proves **seasonality**.
* **PACF (Partial Autocorrelation Function):** Strips out intermediate hours to show the **direct** correlation of a past hour. If PACF spikes at 1 and 2, but drops to zero after, it means only the last 2 hours have a direct impact on the current hour. This tells us how many **lags** are strictly necessary.

---

### Phase 3: Feature Engineering (Supervised Conversion)
Machine Learning models (like XGBoost and Random Forest) cannot read a simple line graph. They need data organized in rows and columns (tabular format, like Excel). We convert the time series into supervised learning features:

1. **Lag Features (t-1 to t-24):** 
   * We look backward. To predict demand at 9:00 AM, we use the actual demand at 8:00 AM (lag 1), 7:00 AM (lag 2), ..., and 9:00 AM yesterday (lag 24) as inputs.
2. **Rolling Statistics (3h, 6h, 24h):**
   * We calculate the average and standard deviation over the last few hours. For example, a 3-hour rolling mean is the average of the last 3 hours. This helps the model see if demand is currently rising or falling overall.
3. **Calendar Features:**
   * **Hour of Day (0-23)** and **Day of Week (0-6)**.
   * **Weekend Flag (0 or 1)** and **Rush Hour Flag (0 or 1)**. This teaches the model that Monday at 8:00 AM is a rush hour, but Sunday at 8:00 AM is not.

---

### Phase 4 & 5: The Models & Forecasting Strategies

#### The Models
* **Random Forest:** Trains a "forest" of decision trees. Each tree votes on the prediction (e.g., "Tree A says 150 rides, Tree B says 160"). We take the average vote. This prevents overfitting.
* **XGBoost (Extreme Gradient Boosting):** Trains decision trees one-by-one. Each new tree focuses entirely on correcting the mistakes made by the previous trees. It is currently one of the most powerful algorithms for tabular data.
* **ARIMA Baseline:** A classic, purely statistical formula. It only looks at its own past values and errors to draw a smooth trend line. It does not use calendar features.

#### Multi-Step Forecasting Strategies (Predicting 12 Hours Ahead)
How do we predict 12 steps into the future? We compared two strategies:
1. **Recursive (Iterative) Strategy:**
   * We train **one** model to predict $t+1$ (the next hour).
   * Once we get the prediction for $t+1$, we treat it as "real" data, feed it back into our lags, recalculate the rolling averages, and use the same model to predict $t+2$.
   * We repeat this step-by-step up to 12.
   * *Pros:* Simple to train. *Cons:* If the first prediction is wrong, the error multiplies in subsequent steps.
2. **Direct Strategy:**
   * We train **twelve separate models**.
   * Model 1 predicts $t+1$, Model 2 predicts $t+2$, ..., Model 12 predicts $t+12$.
   * *Pros:* Errors do not compound. *Cons:* Heavy computation (training 12 models instead of 1) and cannot update rolling averages dynamically.

---

### Phase 6: Understanding the Evaluation Metrics
We evaluate the models using three standard metrics:
* **MAE (Mean Absolute Error):** The average absolute difference between the predicted rides and actual rides. (e.g., "On average, the model was off by 23 rides").
* **RMSE (Root Mean Squared Error):** Similar to MAE but penalizes larger errors. If a model is off by 100 rides once, RMSE goes up significantly.
* **MAPE (Mean Absolute Percentage Error):** The error expressed as a percentage of the actual value. (e.g., "The model's predictions are off by 11.6% on average").

**Why did XGBoost Recursive win?**
XGBoost Recursive achieved the lowest MAPE (**11.62%**). Because recursive forecasting updates its rolling features step-by-step, the model is able to maintain the continuous "shape" of the daily rush hour wave. ARIMA performed worst because it does not know what day of the week or hour it is!

---

## 💬 Resume & Interview Cheat Sheet (Q&A)

### Q1: How did you transform a time series into a supervised learning problem?
**Answer:** "I used the sliding window approach. I shifted the historical demand series backward to create autoregressive lag features (from lag 1 to lag 24) and rolling statistics (3h, 6h, 24h). This allowed me to represent each timestamp as a row of features, mapping past values ($X$) to future target values ($y$)."

### Q2: What is the difference between Recursive and Direct forecasting strategies?
**Answer:** "Recursive forecasting trains a single model to predict one step ahead and iteratively feeds predictions back as lag inputs for subsequent steps. Direct forecasting trains separate, independent models for each individual lookahead horizon. In my project, the Recursive strategy achieved better results (11.6% MAPE) because updating rolling statistics dynamically helped preserve the continuous wave-like daily patterns."

### Q3: Why did you use synthetic data instead of downloading a dataset?
**Answer:** "Using synthetic data modeled after NYC taxi patterns ensured the project was 100% reproducible and self-contained, bypassing API rate limits or large download blocks. I designed the generator to explicitly model real-world complexities: daily commuter rush-hour peaks, weekly weekend nightlife shifts, seasonal trends, and random Gaussian noise."

### Q4: Why did XGBoost outperform the ARIMA baseline?
**Answer:** "ARIMA is a linear model that relies strictly on historical patterns of the target variable. It cannot easily incorporate external tabular features. XGBoost is non-linear and was able to leverage our calendar features—such as the hour of day, day of week, and custom weekday rush-hour indicators—allowing it to predict sharp spikes and weekend nightlife dips that ARIMA completely missed."

### Q5: How did you prevent lookahead bias (data leakage)?
**Answer:** "I split the data chronologically (first 80% train, next 10% validation, last 10% test) instead of using random splits. This ensures the model is never trained on future data. Additionally, when calculating rolling statistics, I only applied them to historical lags (starting at lag 1) rather than the current target demand ($t+0$), ensuring no future information leaks into the features."
