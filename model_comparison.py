
# ==========================================================
# KARNATAKA ELECTRICITY DEMAND FORECASTING
# LINEAR REGRESSION VS RANDOM FOREST COMPARISON
# ==========================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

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
# STEP 1: CREATE OUTPUT AND MODELS FOLDERS
# ==========================================================

os.makedirs("output", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("\n==========================================")
print(" ELECTRICITY DEMAND MODEL COMPARISON")
print("==========================================")

# ==========================================================
# STEP 2: LOAD FEATURED DATASET
# ==========================================================

INPUT_FILE = "output/featured_electricity_data.csv"

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        "Featured dataset not found! Run feature_engineering.py first."
    )

df = pd.read_csv(INPUT_FILE)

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

print("\nFeatured Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# ==========================================================
# STEP 3: SELECT FEATURES AND TARGET
# ==========================================================

features = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168"
]

target = "state_demand"

# Check required columns

required_columns = features + [target]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

X = df[features]
y = df[target]

print("\nSelected Features:")
print(features)

print("\nTarget Variable:", target)

# ==========================================================
# STEP 4: CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================================

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\n==========================================")
print(" DATASET SPLITTING")
print("==========================================")

print("Total Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================================
# STEP 5: LINEAR REGRESSION MODEL
# ==========================================================

print("\nTraining Linear Regression Model...")

linear_model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

print("Linear Regression Training Completed!")

# ==========================================================
# STEP 6: RANDOM FOREST REGRESSION MODEL
# ==========================================================

print("\nTraining Random Forest Model...")

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("Random Forest Training Completed!")

# ==========================================================
# STEP 7: SAVE TRAINED MODELS
# ==========================================================

joblib.dump(
    linear_model,
    "models/linear_regression.pkl"
)

joblib.dump(
    rf_model,
    "models/random_forest.pkl"
)

print("\nTrained models saved successfully!")

# ==========================================================
# STEP 8: EVALUATION FUNCTION
# ==========================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    mse = mean_squared_error(
        actual, predicted
    )

    rmse = np.sqrt(mse)

    actual_values = np.asarray(actual)
    predicted_values = np.asarray(predicted)

    nonzero = actual_values != 0

    if np.any(nonzero):
        mape = np.mean(
            np.abs(
                (actual_values[nonzero] -
                 predicted_values[nonzero]) /
                actual_values[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    r2 = r2_score(
        actual, predicted
    )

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

print("MAE:", round(linear_results[0], 4))
print("MSE:", round(linear_results[1], 4))
print("RMSE:", round(linear_results[2], 4))
print("MAPE:", round(linear_results[3], 4), "%")
print("R2 Score:", round(linear_results[4], 4))

print("\n==========================================")
print(" RANDOM FOREST PERFORMANCE")
print("==========================================")

print("MAE:", round(rf_results[0], 4))
print("MSE:", round(rf_results[1], 4))
print("RMSE:", round(rf_results[2], 4))
print("MAPE:", round(rf_results[3], 4), "%")
print("R2 Score:", round(rf_results[4], 4),)

# ==========================================================
# STEP 10: CREATE MODEL COMPARISON TABLE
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

    "MAPE (%)": [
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

print(comparison.to_string(index=False))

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
# STEP 13: ERROR METRICS COMPARISON GRAPHS
# ==========================================================

metrics_to_plot = [
    "MAE",
    "RMSE",
    "MAPE (%)"
]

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

    filename = (
        metric.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    plt.savefig(
        f"output/{filename}_comparison.png",
        dpi=300
    )

    plt.close()

# ==========================================================
# STEP 14: R2 SCORE COMPARISON GRAPH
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
# STEP 15: IDENTIFY BEST MODEL
# ==========================================================

print("\n==========================================")
print(" FINAL PROJECT RESULT")
print("==========================================")

best_model = comparison.loc[
    comparison["RMSE"].idxmin(),
    "Model"
]

print("Best Model Based on RMSE:", best_model)

print("\nLower MAE, RMSE and MAPE indicate smaller errors.")
print("Higher R2 Score indicates a better model fit.")

# ==========================================================
# STEP 16: FINAL STATUS
# ==========================================================

print("\n==========================================")
print(" ALL FILES SAVED SUCCESSFULLY!")
print("==========================================")

print("\nGenerated Files:")

print("1. output/final_model_comparison.csv")
print("2. output/final_model_predictions.csv")
print("3. output/final_actual_vs_predicted.png")
print("4. output/mae_comparison.png")
print("5. output/rmse_comparison.png")
print("6. output/mape_comparison.png")
print("7. output/final_r2_comparison.png")
print("8. models/linear_regression.pkl")
print("9. models/random_forest.pkl")

print("\nMODEL COMPARISON COMPLETED!")
