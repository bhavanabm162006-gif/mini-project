
# ==========================================================
# KARNATAKA ELECTRICITY DEMAND PREDICTION
# RANDOM FOREST REGRESSION MODEL
# ==========================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# STEP 1: CREATE OUTPUT FOLDER

os.makedirs("output", exist_ok=True)

# STEP 2: LOAD CLEANED DATASET

df = pd.read_csv(
    "output/cleaned_electricity_data.csv"
)

df["TIME STAMP"] = pd.to_datetime(
    df["TIME STAMP"],
    errors="coerce"
)

df["state_demand"] = pd.to_numeric(
    df["state_demand"],
    errors="coerce"
)

df = df.dropna(
    subset=["TIME STAMP", "state_demand"]
)

df = df.sort_values(
    "TIME STAMP"
).reset_index(drop=True)

# STEP 3: FEATURE ENGINEERING

df["hour"] = df["TIME STAMP"].dt.hour
df["day"] = df["TIME STAMP"].dt.day
df["month"] = df["TIME STAMP"].dt.month
df["day_of_week"] = df["TIME STAMP"].dt.dayofweek

df["demand_lag_1"] = df["state_demand"].shift(1)
df["demand_lag_2"] = df["state_demand"].shift(2)
df["demand_lag_4"] = df["state_demand"].shift(4)

df["demand_rolling_mean"] = (
    df["state_demand"]
    .shift(1)
    .rolling(window=4)
    .mean()
)

df = df.dropna().reset_index(drop=True)

# STEP 4: SELECT FEATURES AND TARGET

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

X = df[features]
y = df["state_demand"]

# STEP 5: CHRONOLOGICAL TRAIN-TEST SPLIT

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# STEP 6: CREATE RANDOM FOREST MODEL

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# STEP 7: TRAIN MODEL

model.fit(X_train, y_train)

print("\nRandom Forest Training Completed!")

# STEP 8: PREDICT ELECTRICITY DEMAND

y_pred = model.predict(X_test)

# STEP 9: MODEL EVALUATION

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

nonzero = y_test.values != 0

mape = np.mean(
    np.abs(
        (y_test.values[nonzero] -
         y_pred[nonzero]) /
        y_test.values[nonzero]
    )
) * 100 if np.any(nonzero) else np.nan

print("\nRANDOM FOREST PERFORMANCE")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("MAPE:", mape)
print("R2 Score:", r2)

# STEP 10: SAVE PREDICTIONS

predictions = pd.DataFrame({
    "TIME STAMP": df["TIME STAMP"].iloc[split_index:].values,
    "Actual Demand": y_test.values,
    "Predicted Demand": y_pred,
    "Prediction Error": y_test.values - y_pred
})

predictions.to_csv(
    "output/random_forest_predictions.csv",
    index=False
)

# STEP 11: SAVE METRICS

metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "MAPE", "R2 Score"],
    "Value": [mae, mse, rmse, mape, r2]
})

metrics.to_csv(
    "output/random_forest_metrics.csv",
    index=False
)

# STEP 12: ACTUAL VS PREDICTED GRAPH

plt.figure(figsize=(12, 6))

plt.plot(
    predictions["TIME STAMP"],
    predictions["Actual Demand"],
    label="Actual Demand"
)

plt.plot(
    predictions["TIME STAMP"],
    predictions["Predicted Demand"],
    label="Random Forest Prediction"
)

plt.title("Random Forest - Actual vs Predicted Electricity Demand")

plt.xlabel("Date and Time")
plt.ylabel("Electricity Demand")

plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "output/random_forest_regression.png",
    dpi=300
)

plt.close()

# STEP 13: FEATURE IMPORTANCE

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    "output/random_forest_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "output/random_forest_feature_importance.png",
    dpi=300
)

plt.close()

print("\nRandom Forest Implementation Completed!")

print("\nAll results saved in output folder!")
