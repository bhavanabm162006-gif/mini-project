
import pandas as pd
import os

# -----------------------------------
# 1. File paths
# -----------------------------------

INPUT_FILE = "data/Karnataka_SLDC 2 (2).csv"
OUTPUT_FILE = "output/hourly_electricity_data.csv"

# -----------------------------------
# 2. Load original dataset
# -----------------------------------

print("Loading Karnataka electricity dataset...")

if not os.path.exists(INPUT_FILE):
    print("ERROR: Input CSV file not found!")
    print("Expected location:", os.path.abspath(INPUT_FILE))
    exit()

data = pd.read_csv(INPUT_FILE)

print("\nOriginal dataset loaded successfully!")
print("Dataset shape:", data.shape)

# -----------------------------------
# 3. Clean column names
# -----------------------------------

data.columns = data.columns.str.strip()

print("\nAvailable columns:")
print(data.columns.tolist())

# -----------------------------------
# 4. Check required columns
# -----------------------------------

required_columns = ["TIME STAMP", "state_demand"]

for col in required_columns:
    if col not in data.columns:
        print("ERROR: Missing column:", col)
        exit()

# -----------------------------------
# 5. Select required columns
# -----------------------------------

data = data[["TIME STAMP", "state_demand"]].copy()

# -----------------------------------
# 6. Convert timestamp
# -----------------------------------

print("\nConverting timestamps...")

data["TIME STAMP"] = pd.to_datetime(
    data["TIME STAMP"],
    errors="coerce",
    dayfirst=False
)

# Convert demand to numeric
data["state_demand"] = pd.to_numeric(
    data["state_demand"],
    errors="coerce"
)

# Remove invalid records
data = data.dropna(
    subset=["TIME STAMP", "state_demand"]
)

print("Records after cleaning:", len(data))

# -----------------------------------
# 7. Sort by timestamp
# -----------------------------------

data = data.sort_values("TIME STAMP")

# -----------------------------------
# 8. Check available timestamps
# -----------------------------------

if data.empty:
    print("\nERROR: No valid records found!")
    print("Check the timestamp format in your original CSV.")
    exit()

print("\nTimestamp range:")
print("Start:", data["TIME STAMP"].min())
print("End:", data["TIME STAMP"].max())

# -----------------------------------
# 9. Set timestamp as index
# -----------------------------------

data = data.set_index("TIME STAMP")

# -----------------------------------
# 10. Convert data into hourly format
# -----------------------------------

print("\nGenerating hourly electricity data...")

hourly_data = data.resample("h").mean()

# Fill missing hourly values using interpolation
hourly_data["state_demand"] = (
    hourly_data["state_demand"].interpolate(method="time")
)

# Remove any remaining missing values
hourly_data = hourly_data.dropna()

# -----------------------------------
# 11. Reset index
# -----------------------------------

hourly_data = hourly_data.reset_index()

# -----------------------------------
# 12. Create output folder
# -----------------------------------

os.makedirs("output", exist_ok=True)

# -----------------------------------
# 13. Save processed dataset
# -----------------------------------

hourly_data.to_csv(OUTPUT_FILE, index=False)

# -----------------------------------
# 14. Display results
# -----------------------------------

print("\n======================================")
print("HOURLY DATASET CREATED SUCCESSFULLY!")
print("======================================")

print("Total hourly records:", len(hourly_data))

print("\nFirst five records:")
print(hourly_data.head())

print("\nLast five records:")
print(hourly_data.tail())

print("\nMissing hourly demand values:")
print(hourly_data["state_demand"].isnull().sum())

print("\nDataset information:")
print(hourly_data.info())

print("\nSaved to:", OUTPUT_FILE)

print("\nData preparation completed!")
