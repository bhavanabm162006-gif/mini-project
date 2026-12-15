
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load cleaned dataset
data = pd.read_csv("output/cleaned_electricity_data.csv")

data["TIME STAMP"] = pd.to_datetime(
    data["TIME STAMP"], errors="coerce"
)

data["state_demand"] = pd.to_numeric(
    data["state_demand"], errors="coerce"
)

data = data.dropna(subset=["TIME STAMP", "state_demand"])
data = data.sort_values("TIME STAMP").reset_index(drop=True)

# 2. Create features
data["hour"] = data["TIME STAMP"].dt.hour
data["day"] = data["TIME STAMP"].dt.day
data["month"] = data["TIME STAMP"].dt.month
data["day_of_week"] = data["TIME STAMP"].dt.day_of_week

data["demand_lag_1"] = data["state_demand"].shift(1)
data["demand_lag_2"] = data["state_demand"].shift(2)
data["demand_lag_4"] = data["state_demand"].shift(4)

data["demand_rolling_mean"] = (
    data["state_demand"].shift(1).rolling(window=4).mean()
)

# 3. Remove rows without sufficient historical values
data = data.dropna().reset_index(drop=True)

features = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "demand_lag_1",
    "demand_lag_2",
    "demand_lag_4",
    "demand_rolling_mean"
]

X = data[features]
y = data["state_demand"]

# 4. Chronological train-test split
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 5. Train Linear Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

model.fit(X_train, y_train)

# 6. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\nLINEAR REGRESSION MODEL RESULTS")
print("--------------------------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 7. Save trained model and feature names
os.makedirs("output", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": features
    },
    "output/linear_regression_model.pkl"
)

print("\nModel saved successfully!")
print("File: output/linear_regression_model.pkl")
