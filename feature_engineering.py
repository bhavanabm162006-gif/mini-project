
import pandas as pd
import os

# -----------------------------------
# 1. Load hourly dataset
# -----------------------------------

INPUT_FILE = "output/hourly_electricity_data.csv"
OUTPUT_FILE = "output/featured_electricity_data.csv"

print("Loading hourly electricity dataset...")

data = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully!")
print("Original shape:", data.shape)

# -----------------------------------
# 2. Convert timestamp
# -----------------------------------

data["TIME STAMP"] = pd.to_datetime(data["TIME STAMP"])

# Sort according to timestamp
data = data.sort_values("TIME STAMP").reset_index(drop=True)

# -----------------------------------
# 3. Extract time-based features
# -----------------------------------

print("\nCreating time-based features...")

data["hour"] = data["TIME STAMP"].dt.hour

data["day"] = data["TIME STAMP"].dt.day

data["month"] = data["TIME STAMP"].dt.month

data["day_of_week"] = data["TIME STAMP"].dt.day_of_week

data["is_weekend"] = (
    data["day_of_week"] >= 5
).astype(int)

# -----------------------------------
# 4. Create lag features
# -----------------------------------

print("Creating lag features...")

data["lag_1"] = data["state_demand"].shift(1)

data["lag_24"] = data["state_demand"].shift(24)

data["lag_168"] = data["state_demand"].shift(168)

# -----------------------------------
# 5. Remove missing values
# -----------------------------------

data = data.dropna().reset_index(drop=True)

# -----------------------------------
# 6. Save featured dataset
# -----------------------------------

os.makedirs("output", exist_ok=True)

data.to_csv(OUTPUT_FILE, index=False)

# -----------------------------------
# 7. Display results
# -----------------------------------

print("\n===================================")
print("FEATURE ENGINEERING COMPLETED!")
print("===================================")

print("\nFinal dataset shape:", data.shape)

print("\nAvailable features:")
print(data.columns.tolist())

print("\nFirst five records:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())

print("\nSaved successfully to:", OUTPUT_FILE)

print("\nFeature engineering completed!")
