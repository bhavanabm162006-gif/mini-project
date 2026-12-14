
# ==========================================================
# KARNATAKA ELECTRICITY DEMAND
# LINEAR REGRESSION VS RANDOM FOREST COMPARISON
# ==========================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================================
# STEP 1: CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("output", exist_ok=True)

print("\n==========================================")
print(" ELECTRICITY DEMAND MODEL COMPARISON")
print("==========================================")

# ==========================================================
# STEP 2: LOAD CLEANED DATASET
# ==========================================================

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

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# ==========================================================
# STEP 3: FEATURE ENGINEERING
# ==========================================================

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

# ==========================================================
# STEP 4: SELECT FEATURES AND TARGET
# ==========================================================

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

print("\nSelected Features:")
print(features)

# ==========================================================
# STEP 5: CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================================
# STEP 6: LINEAR REGRESSION
# ==========================================================

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

print("\nLinear Regression Training Completed!")

# ==========================================================
# STEP 7: RANDOM FOREST REGRESSION
# ==========================================================

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("Random Forest Training Completed!")

# ==========================================================
# STEP 8: EVALUATION FUNCTION
# ==========================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    actual_values = np.asarray(actual)
    predicted_values = np.asarray(predicted)

    nonzero = actual_values != 0

    mape = (
        np.mean(
            np.abs(
                (actual_values[nonzero] -
                 predicted_values[nonzero]) /
                actual_values[nonzero]
            )
        ) * 100
        if np.any(nonzero)
        else np.nan
    )

    r2 = r2_score(actual, predicted)

    return mae, mse, rmse, mape, r2


# ==========================================================
# STEP 9: CALCULATE MODEL PERFORMANCE
# ==========================================================

linear_results = calculate_metrics(
    y_test,
    linear_predictions
)

rf_results = calculate_metrics(
    y_test,
    rf_predictions
)

print("\n==========================================")
print(" LINEAR REGRESSION PERFORMANCE")
print("==========================================")

print("MAE:", linear_results[0])
print("MSE:", linear_results[1])
print("RMSE:", linear_results[2])
print("MAPE:", linear_results[3])
print("R2 Score:", linear_results[4])

print("\n==========================================")
print(" RANDOM FOREST PERFORMANCE")
print("==========================================")

print("MAE:", rf_results[0])
print("MSE:", rf_results[1])
print("RMSE:", rf_results[2])
print("MAPE:", rf_results[3])
print("R2 Score:", rf_results[4])

# ==========================================================
# STEP 10: CREATE COMPARISON TABLE
# ==========================================================

comparison = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Random Forest Regression"
    ],

    "MAE": [
        linear_results[0],
        rf_results[0]
    ],

    "MSE": [
        linear_results[1],
        rf_results[1]
    ],

    "RMSE": [
        linear_results[2],
        rf_results[2]
    ],

    "MAPE": [
        linear_results[3],
        rf_results[3]
    ],

    "R2 Score": [
        linear_results[4],
        rf_results[4]
    ]

})

print("\n==========================================")
print(" FINAL MODEL COMPARISON")
print("==========================================")

print(comparison)

comparison.to_csv(
    "output/final_model_comparison.csv",
    index=False
)

# ==========================================================
# STEP 11: SAVE ACTUAL VS PREDICTED RESULTS
# ==========================================================

prediction_results = pd.DataFrame({

    "TIME STAMP":
        df["TIME STAMP"].iloc[split_index:].values,

    "Actual Demand":
        y_test.values,

    "Linear Regression":
        linear_predictions,

    "Random Forest":
        rf_predictions

})

prediction_results.to_csv(
    "output/final_model_predictions.csv",
    index=False
)

# ==========================================================
# STEP 12: ACTUAL VS PREDICTED GRAPH
# ==========================================================

plt.figure(figsize=(14, 6))

plt.plot(
    prediction_results["TIME STAMP"],
    prediction_results["Actual Demand"],
    label="Actual Demand"
)

plt.plot(
    prediction_results["TIME STAMP"],
    prediction_results["Linear Regression"],
    label="Linear Regression"
)

plt.plot(
    prediction_results["TIME STAMP"],
    prediction_results["Random Forest"],
    label="Random Forest"
)

plt.title("Actual vs Predicted Electricity Demand")

plt.xlabel("Date and Time")
plt.ylabel("Electricity Demand")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "output/final_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# ==========================================================
# STEP 13: ERROR METRICS COMPARISON GRAPH
# ==========================================================

metrics_to_plot = ["MAE", "RMSE", "MAPE"]

for metric in metrics_to_plot:

    plt.figure(figsize=(8, 5))

    plt.bar(
        comparison["Model"],
        comparison[metric]
    )

    plt.title(metric + " Comparison")

    plt.xlabel("Machine Learning Models")
    plt.ylabel(metric)

    plt.xticks(rotation=10)

    plt.tight_layout()

    plt.savefig(
        f"output/{metric.lower()}_comparison.png",
        dpi=300
    )

    plt.close()

# ==========================================================
# STEP 14: R2 SCORE COMPARISON
# ==========================================================

plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Model"],
    comparison["R2 Score"]
)

plt.title("R2 Score Comparison")

plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")

plt.tight_layout()

plt.savefig(
    "output/final_r2_comparison.png",
    dpi=300
)

plt.close()

# ==========================================================
# STEP 15: IDENTIFY BETTER MODEL
# ==========================================================

print("\n==========================================")
print(" FINAL PROJECT RESULT")
print("==========================================")

if rf_results[4] > linear_results[4]:

    print("Random Forest has a higher R2 Score.")

elif linear_results[4] > rf_results[4]:

    print("Linear Regression has a higher R2 Score.")

else:

    print("Both models have equal R2 Scores.")

print("\nLower MAE, RMSE and MAPE indicate smaller prediction errors.")

print("\nAll comparison files saved successfully!")

print("\nMODEL COMPARISON COMPLETED!")
