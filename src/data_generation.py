import os
import numpy as np
import pandas as pd

def generate_taxi_data(start_date="2025-05-20", end_date="2026-05-19", output_dir="data"):
    """
    Generates realistic synthetic hourly NYC-style taxi demand data.
    
    The data includes:
    1. Daily seasonality (rush hours, night drops)
    2. Weekly seasonality (weekend patterns, Friday/Saturday night peaks)
    3. Yearly trend (growth over time)
    4. Random Gaussian noise
    """
    print(f"Generating synthetic taxi demand from {start_date} to {end_date}...")
    
    # Generate hourly datetime index
    date_range = pd.date_range(start=f"{start_date} 00:00:00", end=f"{end_date} 23:00:00", freq="h")
    n_hours = len(date_range)
    
    # Base demand level
    base_demand = 150.0
    
    # Long-term trend: subtle upward linear growth (5% growth over the year)
    trend = np.linspace(0, 15, n_hours)
    
    # Extract temporal components
    hours = date_range.hour
    day_of_week = date_range.dayofweek # 0=Monday, 6=Sunday
    day_of_year = date_range.dayofyear
    
    # Daily seasonality: peaks around 08:00 (morning rush) and 18:00 (evening rush)
    # Plus a dip in the early morning (03:00 - 05:00)
    daily_pattern = np.zeros(n_hours)
    for i, h in enumerate(hours):
        # Morning rush hour peak
        morning_peak = 60 * np.exp(-((h - 8.5) / 1.5) ** 2)
        # Evening rush hour peak
        evening_peak = 100 * np.exp(-((h - 18.0) / 2.5) ** 2)
        # Late night dip
        night_dip = -80 * np.exp(-((h - 4.0) / 2.0) ** 2)
        # Steady baseline variation
        steady = 20 * np.sin(2 * np.pi * h / 24)
        
        daily_pattern[i] = morning_peak + evening_peak + night_dip + steady

    # Weekly seasonality: Weekends have higher baseline and shifted peaks (late night activities)
    weekly_pattern = np.zeros(n_hours)
    for i, (day, h) in enumerate(zip(day_of_week, hours)):
        # Friday/Saturday night peaks (10 PM to 2 AM)
        if day in [4, 5]: # Friday or Saturday
            if h >= 21 or h <= 2:
                weekly_pattern[i] = 40
            else:
                weekly_pattern[i] = 10
        elif day == 6: # Sunday
            weekly_pattern[i] = -15 # generally slower sunday morning/afternoon
        else:
            weekly_pattern[i] = 0 # standard weekday
            
    # Yearly seasonality: higher demand in winter (Jan-Feb) and autumn (Oct-Nov)
    yearly_pattern = 30 * np.sin(2 * np.pi * day_of_year / 365 + 1.0)
    
    # Combine signals
    demand = base_demand + trend + daily_pattern + weekly_pattern + yearly_pattern
    
    # Add random noise (normal distribution)
    # Standard deviation scales with the demand level (larger demand = larger variance)
    noise = np.random.normal(loc=0.0, scale=15.0 + 0.05 * demand, size=n_hours)
    demand = demand + noise
    
    # Clip demand to be non-negative integers
    demand = np.clip(demand, 5, None)
    demand = np.round(demand).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        "timestamp": date_range,
        "demand": demand
    })
    
    df.set_index("timestamp", inplace=True)
    
    # Ensure directory exists
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "taxi_demand.csv")
    df.to_csv(output_path)
    print(f"Data successfully saved to {output_path} ({df.shape[0]} records).")
    return df

if __name__ == "__main__":
    df = generate_taxi_data()
    print(df.head())
    print("\nDemand Summary Statistics:")
    print(df.describe())
