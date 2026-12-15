
import requests

url = "http://127.0.0.1:5000/predict"

# Sample input values for testing
data = {
    "hour": 14,
    "day": 15,
    "month": 8,
    "day_of_week": 3,
    "demand_lag_1": 9500,
    "demand_lag_2": 9450,
    "demand_lag_4": 9400,
    "demand_rolling_mean": 9425
}

response = requests.post(url, json=data)

print("Status Code:", response.status_code)
print("Prediction Result:")
print(response.json())
