
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os

# ---------------------------------
# 1. Create Flask Application
# ---------------------------------

app = Flask(__name__)

# Enable communication with frontend
CORS(app)

# ---------------------------------
# 2. Load Trained Machine Learning Model
# ---------------------------------

MODEL_PATH = os.path.join(
    "output",
    "linear_regression_model.pkl"
)

try:
    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    features = saved_data["features"]

    print("Machine Learning Model Loaded Successfully!")

except FileNotFoundError:
    print("Error: Trained model file not found!")
    print("Please run model_training.py first.")
    raise

# ---------------------------------
# 3. Home Route
# ---------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Welcome to Electricity Consumption Analysis and Forecasting API",
        "status": "Backend Running Successfully"
    })


# ---------------------------------
# 4. Electricity Demand Prediction
# ---------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Receive input from frontend
        input_data = request.get_json()

        if not isinstance(input_data, dict):
            return jsonify({
                "error": "Please provide input as JSON."
            }), 400

        # Check required features
        missing_features = [
            feature for feature in features
            if feature not in input_data
        ]

        if missing_features:
            return jsonify({
                "error": "Missing required input features.",
                "missing_features": missing_features
            }), 400

        # Convert input values to numeric values
        values = []

        for feature in features:

            value = float(input_data[feature])

            if not pd.notna(value):
                return jsonify({
                    "error": f"Invalid value for {feature}"
                }), 400

            values.append(value)

        # Prepare input for model
        input_df = pd.DataFrame(
            [values],
            columns=features
        )

        # Predict electricity demand
        prediction = model.predict(input_df)[0]

        # Return prediction result
        return jsonify({
            "status": "success",
            "predicted_electricity_demand": round(
                float(prediction), 2
            )
        })

    except (TypeError, ValueError):
        return jsonify({
            "error": "Please enter valid numeric values."
        }), 400

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 500


# ---------------------------------
# 5. Run Flask Application
# ---------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
 