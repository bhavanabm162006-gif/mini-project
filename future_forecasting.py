
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

print("\nFUTURE ELECTRICITY DEMAND FORECASTING")
print("=" * 50)

# STEP 1: Create output folder
os.makedirs("output", exist_ok=True)

# STEP 2: Load historical hourly dataset
df = pd.read_csv("output/hourly_electricity_data.csv")

df["TIME STAMP"] = pd.to_datetime(
    df["TIME STAMP"], errors="coerce"
)

df["state_demand"] = pd.to_numeric(
    df["state_demand"], errors="coerce"
)

df = df.dropna(
    subset=["TIME STAMP", "state_demand"]
)

df = df.sort_values("TIME STAMP")
df = df.drop_duplicates(subset=["TIME STAMP"])

print("\nDataset loaded successfully!")
print("Historical records:", len(df))

# STEP 3: Prepare historical demand
df = df.set_index("TIME STAMP")

history = df["state_demand"].astype(float).copy()

# Check hourly continuity
expected_index = pd.date_range(
    start=history.index.min(),
    end=history.index.max(),
    freq="h"
)

if not history.index.equals(expected_index):
    raise ValueError(
        "Hourly timestamps are missing or irregular. "
        "Please check hourly_electricity_data.csv."
    )

print("Last recorded timestamp:", history.index[-1])
print("Last recorded demand:", round(history.iloc[-1], 2))

# STEP 4: Load trained Random Forest model
model_path = "models/random_forest.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError(
        "Random Forest model not found. "
        "Run model_comparison.py first."
    )

model = joblib.load(model_path)

print("\nRandom Forest model loaded successfully!")

# STEP 5: Define model features
feature_names = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168"
]

# STEP 6: Forecast next 24 hours
FORECAST_STEPS = 24

forecast_results = []

for step in range(1, FORECAST_STEPS + 1):

    # Next hour
    next_time = history.index[-1] + pd.Timedelta(hours=1)

    # Calendar features
    hour = next_time.hour
    day = next_time.day
    month = next_time.month
    day_of_week = next_time.dayofweek
    is_weekend = 1 if day_of_week >= 5 else 0

    # Lag features
    lag_1 = history.loc[
        next_time - pd.Timedelta(hours=1)
    ]

    lag_24 = history.loc[
        next_time - pd.Timedelta(hours=24)
    ]

    lag_168 = history.loc[
        next_time - pd.Timedelta(hours=168)
    ]

    # Prepare input
    input_data = pd.DataFrame([[
        hour,
        day,
        month,
        day_of_week,
        is_weekend,
        lag_1,
        lag_24,
        lag_168
    ]], columns=feature_names)

    # Predict demand
    predicted_demand = model.predict(input_data)[0]

    # Prevent negative predictions
    predicted_demand = max(0, predicted_demand)

    # Store forecast
    forecast_results.append({
        "TIME STAMP": next_time,
        "Predicted Demand": predicted_demand
    })

    # Add prediction to history for recursive forecasting
    history.loc[next_time] = predicted_demand

    print(
        f"Hour {step:02d}: "
        f"{next_time} -> {predicted_demand:.2f}"
    )

# STEP 7: Save forecast results
forecast_df = pd.DataFrame(forecast_results)

forecast_df.to_csv(
    "output/future_demand_predictions.csv",
    index=False
)

print("\n24-hour forecast generated successfully!")

# STEP 8: Display forecast summary
print("\nFORECAST SUMMARY")
print("-" * 40)

print(
    "Average predicted demand:",
    round(forecast_df["Predicted Demand"].mean(), 2)
)

print(
    "Maximum predicted demand:",
    round(forecast_df["Predicted Demand"].max(), 2)
)

print(
    "Minimum predicted demand:",
    round(forecast_df["Predicted Demand"].min(), 2)
)

# STEP 9: Plot historical and future demand
plt.figure(figsize=(13, 6))

plt.plot(
    df.index[-100:],
    df["state_demand"].tail(100),
    label="Historical Demand"
)

plt.plot(
    forecast_df["TIME STAMP"],
    forecast_df["Predicted Demand"],
    marker="o",
    label="Random Forest Forecast"
)

plt.title("Karnataka Electricity Demand - Next 24 Hours")
plt.xlabel("Time")
plt.ylabel("Electricity Demand")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "output/future_demand_forecast.png"
)

plt.show()

print("\nOUTPUT FILES CREATED:")
print("1. output/future_demand_predictions.csv")
print("2. output/future_demand_forecast.png")

print("\nFUTURE FORECASTING COMPLETED!")
