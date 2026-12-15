
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

print("\nFUTURE ELECTRICITY DEMAND FORECASTING")
print("=" * 45)

# STEP 1: Create output folder
os.makedirs("output", exist_ok=True)

# STEP 2: Load cleaned dataset
df = pd.read_csv("output/cleaned_electricity_data.csv")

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

# STEP 3: Find the most common time interval
time_differences = df["TIME STAMP"].diff().dropna()
time_interval = time_differences.mode().iloc[0]

print("\nDataset loaded successfully!")
print("Historical records:", len(df))
print("Most common time interval:", time_interval)
print("Last recorded timestamp:", df["TIME STAMP"].iloc[-1])

# STEP 4: Prepare historical data
timestamps = df["TIME STAMP"].tolist()
demand_values = df["state_demand"].astype(float).tolist()

if len(demand_values) < 5:
    raise ValueError("Not enough records for forecasting.")

# STEP 5: Create training features
def create_features(timestamp, history):

    return [
        timestamp.hour,
        timestamp.day,
        timestamp.month,
        timestamp.day_of_week,
        history[-1],
        history[-2],
        history[-4],
        np.mean(history[-4:])
    ]

feature_names = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "demand_lag_1",
    "demand_lag_2",
    "demand_lag_4",
    "demand_rolling_mean"
]

X_train = []
y_train = []

for i in range(4, len(demand_values)):

    features = create_features(
        timestamps[i], demand_values[:i]
    )

    X_train.append(features)
    y_train.append(demand_values[i])

X_train = pd.DataFrame(
    X_train, columns=feature_names
)

y_train = np.array(y_train)

print("\nTraining records:", len(X_train))

# STEP 6: Train Linear Regression model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

model.fit(X_train, y_train)

print("\nLinear Regression model trained successfully!")

# STEP 7: Forecast next 24 records
FORECAST_STEPS = 24

history = demand_values.copy()
last_timestamp = timestamps[-1]

forecast_results = []

for step in range(1, FORECAST_STEPS + 1):

    next_timestamp = last_timestamp + (
        time_interval * step
    )

    features = create_features(
        next_timestamp, history
    )

    input_data = pd.DataFrame(
        [features], columns=feature_names
    )

    predicted_demand = model.predict(input_data)[0]

    # Prevent physically impossible negative demand
    predicted_demand = max(0, predicted_demand)

    forecast_results.append({
        "TIME STAMP": next_timestamp,
        "Predicted Demand": predicted_demand
    })

    # Use prediction for the next forecast step
    history.append(predicted_demand)

# STEP 8: Save forecast results
forecast_df = pd.DataFrame(forecast_results)

forecast_df.to_csv(
    "output/future_electricity_forecast.csv",
    index=False
)

print("\nFuture forecast generated successfully!")
print(forecast_df.to_string(index=False))

# STEP 9: Plot historical and future demand
plt.figure(figsize=(12, 6))

plt.plot(
    df["TIME STAMP"].tail(100),
    df["state_demand"].tail(100),
    label="Historical Demand"
)

plt.plot(
    forecast_df["TIME STAMP"],
    forecast_df["Predicted Demand"],
    marker="o",
    label="Future Predicted Demand"
)

plt.title("Future Electricity Demand Forecasting")
plt.xlabel("Time")
plt.ylabel("Electricity Demand")
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "output/future_electricity_forecast.png"
)

plt.show()

print("\nForecast CSV saved successfully!")
print("Forecast graph saved successfully!")
print("\nFUTURE FORECASTING COMPLETED!")
