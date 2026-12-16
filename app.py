



from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# ==========================================
# PROJECT DIRECTORIES
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

HOURLY_FILE = os.path.join(
    OUTPUT_DIR,
    "hourly_electricity_data.csv"
)

COMPARISON_FILE = os.path.join(
    OUTPUT_DIR,
    "final_model_comparison.csv"
)

FORECAST_FILE = os.path.join(
    OUTPUT_DIR,
    "future_demand_predictions.csv"
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "random_forest.pkl"
)

FEATURES = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168"
]



# ==========================================
# LOAD HOURLY DATASET
# ==========================================

def load_hourly_data():

    if not os.path.exists(HOURLY_FILE):
        raise FileNotFoundError(
            "Hourly electricity dataset not found: " + HOURLY_FILE
        )

    df = pd.read_csv(HOURLY_FILE)

    if "TIME STAMP" not in df.columns:
        raise ValueError("TIME STAMP column is missing.")

    if "state_demand" not in df.columns:
        raise ValueError("state_demand column is missing.")

    df["TIME STAMP"] = pd.to_datetime(
        df["TIME STAMP"], errors="coerce"
    )

    df["state_demand"] = pd.to_numeric(
        df["state_demand"], errors="coerce"
    )

    df = df.dropna(
        subset=["TIME STAMP", "state_demand"]
    )

    df = df.sort_values(
        "TIME STAMP"
    ).reset_index(drop=True)

    return df


# ==========================================
# IDENTIFY FORECAST CSV COLUMNS
# ==========================================

def get_forecast_columns(df):

    timestamp_candidates = [
        "timestamp",
        "TIME STAMP",
        "time",
        "date"
    ]

    demand_candidates = [
        "predicted_demand",
        "Predicted Demand",
        "predicted demand",
        "predicted_electricity_demand",
        "forecast",
        "prediction",
        "state_demand"
    ]

    timestamp_col = next(
        (
            col for col in timestamp_candidates
            if col in df.columns
        ),
        None
    )

    demand_col = next(
        (
            col for col in demand_candidates
            if col in df.columns
        ),
        None
    )

    if timestamp_col is None or demand_col is None:

        raise ValueError(
            "Could not identify forecast columns. "
            "Available columns: " + str(df.columns.tolist())
        )

    return timestamp_col, demand_col


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
@app.route("/dashboard")
def home():

    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )


# ==========================================
# FRONTEND CSS AND JS FILES
# ==========================================

@app.route("/<path:filename>")
def frontend_files(filename):

    return send_from_directory(
        FRONTEND_DIR,
        filename
    )


# ==========================================
# BACKEND HEALTH CHECK
# ==========================================

@app.route("/api/health")
def health():

    return jsonify({

        "status": "success",

        "message": "Electricity Demand Prediction Backend is running"

    })


# ==========================================
# DASHBOARD SUMMARY
# ==========================================

@app.route("/api/summary")
def summary():

    try:

        df = load_hourly_data()

        demand = df["state_demand"]

        forecast_hours = 0

        if os.path.exists(FORECAST_FILE):

            forecast_df = pd.read_csv(FORECAST_FILE)

            forecast_hours = len(forecast_df)

        return jsonify({

            "status": "success",

            "total_records": int(len(df)),

            "latest_demand": float(demand.iloc[-1]),

            "average_demand": float(demand.mean()),

            "maximum_demand": float(demand.max()),

            "minimum_demand": float(demand.min()),

            "forecast_hours": int(forecast_hours)

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ==========================================
# HISTORICAL ELECTRICITY DATA
# ==========================================

@app.route("/api/historical")
def historical():

    try:

        df = load_hourly_data()

        limit = request.args.get(
            "limit",
            default=100,
            type=int
        )

        limit = max(1, min(limit, 10000))

        df = df.tail(limit)

        data = []

        for _, row in df.iterrows():

            data.append({

                "timestamp": row["TIME STAMP"].strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

                "demand": float(row["state_demand"])

            })

        return jsonify({

            "status": "success",

            "data": data

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ==========================================
# MODEL COMPARISON
# ==========================================

@app.route("/api/model-comparison")
def model_comparison():

    try:

        if not os.path.exists(COMPARISON_FILE):

            raise FileNotFoundError(
                "Model comparison CSV not found. "
                "Run model_comparison.py first."
            )

        df = pd.read_csv(COMPARISON_FILE)

        df = df.replace(
            [np.inf, -np.inf],
            np.nan
        )

        df = df.astype(object).where(
            pd.notna(df),
            None
        )

        return jsonify({

            "status": "success",

            "data": df.to_dict(orient="records")

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ==========================================
# 24-HOUR FUTURE FORECAST
# ==========================================

@app.route("/api/forecast")
def forecast():

    try:

        if not os.path.exists(FORECAST_FILE):

            raise FileNotFoundError(
                "Future forecast CSV not found. "
                "Run future_forecasting.py first."
            )

        # Read future forecast CSV

        df = pd.read_csv(FORECAST_FILE)

        # Identify correct column names

        timestamp_col, demand_col = get_forecast_columns(df)

        # Convert timestamp and demand values

        df[timestamp_col] = pd.to_datetime(
            df[timestamp_col],
            errors="coerce"
        )

        df[demand_col] = pd.to_numeric(
            df[demand_col],
            errors="coerce"
        )

        # Remove invalid rows

        df = df.dropna(
            subset=[timestamp_col, demand_col]
        )

        # Sort forecast chronologically

        df = df.sort_values(
            timestamp_col
        )

        data = []

        for _, row in df.iterrows():

            data.append({

                "timestamp": row[timestamp_col].strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),

                "predicted_demand": float(
                    row[demand_col]
                )

            })

        return jsonify({

            "status": "success",

            "total_forecast_hours": len(data),

            "data": data

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ==========================================
# AUTOMATICALLY FETCH LATEST FEATURES
# ==========================================

@app.route("/api/latest-features")
def latest_features():

    try:

        df = load_hourly_data()

        if len(df) < 168:

            return jsonify({

                "status": "error",

                "message": "Not enough historical records."

            }), 400

        latest_timestamp = df.iloc[-1]["TIME STAMP"]

        next_timestamp = (
            latest_timestamp + pd.Timedelta(hours=1)
        )

        features = {

            "hour": int(next_timestamp.hour),

            "day": int(next_timestamp.day),

            "month": int(next_timestamp.month),

            "day_of_week": int(next_timestamp.dayofweek),

            "is_weekend": int(
                next_timestamp.dayofweek >= 5
            ),

            "lag_1": float(
                df.iloc[-1]["state_demand"]
            ),

            "lag_24": float(
                df.iloc[-24]["state_demand"]
            ),

            "lag_168": float(
                df.iloc[-168]["state_demand"]
            )

        }

        return jsonify({

            "status": "success",

            "features": features,

            "latest_timestamp": str(latest_timestamp),

            "prediction_timestamp": str(next_timestamp)

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ==========================================
# AUTOMATIC NEXT-HOUR FORECAST
# ==========================================

@app.route("/api/automatic-forecast")
def automatic_forecast():

    try:
        # Load latest available historical data
        df = load_hourly_data()

        if len(df) < 168:
            return jsonify({
                "status": "error",
                "message": "Not enough historical records."
            }), 400

        # Get latest timestamp
        latest_timestamp = df.iloc[-1]["TIME STAMP"]

        # Identify next hour
        next_timestamp = (
            latest_timestamp + pd.Timedelta(hours=1)
        )

        # Generate input features
        features = {
            "hour": int(next_timestamp.hour),
            "day": int(next_timestamp.day),
            "month": int(next_timestamp.month),
            "day_of_week": int(next_timestamp.day_of_week),
            "is_weekend": int(next_timestamp.day_of_week >= 5),
            "lag_1": float(df.iloc[-1]["state_demand"]),
            "lag_24": float(df.iloc[-24]["state_demand"]),
            "lag_168": float(df.iloc[-168]["state_demand"])
        }

        # Prepare model input
        input_df = pd.DataFrame(
            [features],
            columns=FEATURES
        )

        # Load Random Forest model
        model = joblib.load(MODEL_FILE)

        # Generate prediction
        prediction = float(model.predict(input_df)[0])

        # Return forecast result
        return jsonify({
            "status": "success",
            "latest_timestamp": str(latest_timestamp),
            "prediction_timestamp": str(next_timestamp),
            "predicted_electricity_demand": prediction,
            "model_used": "Random Forest Regression"
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

# ==========================================
# ELECTRICITY DEMAND PREDICTION
# ==========================================

# ==========================================
# FEATURES FOR MANUALLY SELECTED DATE AND HOUR
# ==========================================

@app.route("/api/features-for-time")
def features_for_time():

    try:
        df = load_hourly_data()
        print("FIRST 10 TIMESTAMPS:")
        print(df["TIME STAMP"].head(10))

        print("LAST 10 TIMESTAMPS:")
        print(df["TIME STAMP"].tail(10))

        print("DATE RANGE:")
        print(df["TIME STAMP"].min())
        print(df["TIME STAMP"].max())

        selected_date = request.args.get("date")
        selected_hour = request.args.get("hour")

        if not selected_date or selected_hour is None:
            return jsonify({
                "status": "error",
                "message": "Please select a date and hour."
            }), 400

        hour = int(selected_hour)

        if hour < 0 or hour > 23:
            return jsonify({
                "status": "error",
                "message": "Hour must be between 0 and 23."
            }), 400

        selected_timestamp = (
            pd.to_datetime(selected_date) +
            pd.Timedelta(hours=hour)
        )

        # Find the selected date and hour
        matching_rows = df.index[
            df["TIME STAMP"] == selected_timestamp
        ].tolist()

        if not matching_rows:
            return jsonify({
                "status": "error",
                "message": "No electricity data found for this date and hour."
            }), 404

        index = matching_rows[0]

        # We need 168 previous hourly records
        if index < 168:
            return jsonify({
                "status": "error",
                "message": "Not enough previous records for prediction."
            }), 400

        # Check that the required previous timestamps exist
        required_times = {
            index - 1: selected_timestamp - pd.Timedelta(hours=1),
            index - 24: selected_timestamp - pd.Timedelta(hours=24),
            index - 168: selected_timestamp - pd.Timedelta(hours=168)
        }

        for previous_index, expected_time in required_times.items():
            if df.iloc[previous_index]["TIME STAMP"] != expected_time:
                return jsonify({
                    "status": "error",
                    "message": "Required historical hourly data is missing."
                }), 400

        # Generate selected time features
        features = {
            "hour": int(selected_timestamp.hour),
            "day": int(selected_timestamp.day),
            "month": int(selected_timestamp.month),
            "day_of_week": int(selected_timestamp.dayofweek),
            "is_weekend": int(selected_timestamp.dayofweek >= 5),

            "lag_1": float(df.iloc[index - 1]["state_demand"]),
            "lag_24": float(df.iloc[index - 24]["state_demand"]),
            "lag_168": float(df.iloc[index - 168]["state_demand"])
        }

        return jsonify({
            "status": "success",
            "features": features,
            "selected_timestamp": str(selected_timestamp),
            "actual_demand": float(df.iloc[index]["state_demand"])
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data:

            return jsonify({

                "status": "error",

                "message": "No input data received."

            }), 400

        # Check required features

        for feature in FEATURES:

            if feature not in data:

                return jsonify({

                    "status": "error",

                    "message": f"Missing feature: {feature}"

                }), 400

        # Prepare input values

        input_values = {}

        for feature in FEATURES:

            value = float(data[feature])

            if not np.isfinite(value):

                return jsonify({

                    "status": "error",

                    "message": f"Invalid value for {feature}"

                }), 400

            input_values[feature] = value

        input_df = pd.DataFrame(
            [input_values],
            columns=FEATURES
        )

        # Load trained Random Forest model

        if not os.path.exists(MODEL_FILE):

            raise FileNotFoundError(
                "Random Forest model not found. "
                "Run model_comparison.py first."
            )

        model = joblib.load(MODEL_FILE)

        # Generate prediction

        prediction = model.predict(input_df)[0]

        return jsonify({

            "status": "success",

            "predicted_electricity_demand": float(
                prediction
            )

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
