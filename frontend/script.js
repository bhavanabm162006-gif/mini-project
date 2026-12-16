
/* ==========================================
   ELECTRICITY DEMAND FORECASTING SYSTEM
========================================== */

const form = document.getElementById("predictionForm");

const resultBox = document.getElementById("result");

const predictedValue = document.getElementById("predicted-value");

const featureStatus = document.getElementById("feature-status");

const connectionStatus = document.getElementById("connection-status");

const predictButton = document.getElementById("predictButton");

const forecastStatus = document.getElementById("forecast-status");

const comparisonStatus = document.getElementById("comparison-status");

let latestFeatures = null;
let selectedActualDemand = null;

let comparisonCharts = {};


/* ==========================================
   1. LATEST PREDICTION CHART
========================================== */

const predictionChart = new Chart(
    document.getElementById("predictionChart"),
    {
        type: "bar",

        data: {
            labels: [
                "Previous Actual Demand",
                "Predicted Demand"
            ],

            datasets: [{
                label: "Electricity Demand",

                data: [0, 0],

                backgroundColor: [
                    "#3977d5",
                    "#16a34a"
                ],

                borderRadius: 10,

                barThickness: 70
            }]
        },

        options: {
            responsive: true,

            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                y: {
                    beginAtZero: true,

                    title: {
                        display: true,
                        text: "Electricity Demand"
                    }
                }
            }
        }
    }
);


/* ==========================================
   2. FUTURE FORECAST CHART
========================================== */

const futureForecastChart = new Chart(
    document.getElementById("futureForecastChart"),
    {
        type: "line",

        data: {
            labels: [],

            datasets: [{
                label: "Predicted Electricity Demand",

                data: [],

                borderColor: "#315caa",

                backgroundColor: "rgba(49, 92, 170, 0.15)",

                fill: true,

                tension: 0.35,

                borderWidth: 3,

                pointRadius: 3,

                pointBackgroundColor: "#315caa"
            }]
        },

        options: {
            responsive: true,

            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: true
                }
            },

            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Future Time"
                    }
                },

                y: {
                    beginAtZero: false,

                    title: {
                        display: true,
                        text: "Predicted Electricity Demand"
                    }
                }
            }
        }
    }
);


/* ==========================================
   3. AUTOMATICALLY LOAD LATEST FEATURES
========================================== */

async function loadLatestFeatures() {

    try {

        featureStatus.textContent =
            "Fetching latest values from dataset...";

        connectionStatus.textContent = "Connecting";

        const response = await fetch("/api/latest-features");

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(
                data.message || "Unable to load dataset."
            );
        }

        latestFeatures = data.features;


        // TIME FEATURES

        document.getElementById("hour").value =
            latestFeatures.hour;

        document.getElementById("day").value =
            latestFeatures.day;

        document.getElementById("month").value =
            latestFeatures.month;

        document.getElementById("day_of_week").value =
            latestFeatures.day_of_week;

        document.getElementById("is_weekend").value =
            latestFeatures.is_weekend ? "Yes" : "No";


        // PREVIOUS DEMAND VALUES

        document.getElementById("lag_1").value =
            latestFeatures.lag_1.toFixed(2);

        document.getElementById("lag_24").value =
            latestFeatures.lag_24.toFixed(2);

        document.getElementById("lag_168").value =
            latestFeatures.lag_168.toFixed(2);


        // STATUS

        featureStatus.textContent =
            "Latest dataset values loaded successfully. Prediction time: " +
            new Date(data.prediction_timestamp).toLocaleString();

        connectionStatus.textContent = "Connected";

        connectionStatus.style.background = "#dcfce7";

        connectionStatus.style.color = "#166534";


        // UPDATE ACTUAL DEMAND CHART

        predictionChart.data.datasets[0].data = [
            latestFeatures.lag_1,
            0
        ];

        predictionChart.update();


    } catch (error) {

        console.error("Feature loading error:", error);

        latestFeatures = null;

        featureStatus.textContent = error.message;

        connectionStatus.textContent = "Error";

        connectionStatus.style.background = "#fee2e2";

        connectionStatus.style.color = "#b91c1c";

    }

}
/* ==========================================
   AUTOMATIC NEXT-HOUR FORECAST
========================================== */

async function loadAutomaticForecast() {

    try {

        const response = await fetch("/api/automatic-forecast");

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(
                data.message || "Unable to load automatic forecast."
            );
        }

        console.log("Automatic Forecast:", data);
        document.getElementById("automatic-predicted-value").textContent =
    Number(data.predicted_electricity_demand).toFixed(2);

document.getElementById("automatic-prediction-time").textContent =
    "Forecast time: " +
    new Date(data.prediction_timestamp).toLocaleString();

document.getElementById("automatic-forecast-status").textContent =
    "Automatic forecast generated successfully.";

        // Display forecast in console
        console.log(
            "Predicted Electricity Demand:",
            data.predicted_electricity_demand
        );

        console.log(
            "Prediction Time:",
            data.prediction_timestamp
        );

    } catch (error) {

        console.error("Automatic forecast error:", error);

    }

}

/* ==========================================
   FETCH FEATURES FOR SELECTED DATE AND HOUR
========================================== */

async function loadSelectedFeatures() {

    const selectedDate = document.getElementById("selectedDate").value;
    const selectedHour = document.getElementById("selectedHour").value;

    if (!selectedDate || selectedHour === "") {
        return;
    }

    try {

        featureStatus.textContent =
            "Loading selected date and hour...";

        const response = await fetch(
            `/api/features-for-time?date=${encodeURIComponent(selectedDate)}&hour=${encodeURIComponent(selectedHour)}`
        );

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "Unable to load selected data.");
        }

        latestFeatures = data.features;
        console.log("Selected features:", latestFeatures);
console.log("Actual demand:", selectedActualDemand);
        selectedActualDemand = Number(data.actual_demand);

        // Update time features

        document.getElementById("hour").value =
            latestFeatures.hour;

        document.getElementById("day").value =
            latestFeatures.day;

        document.getElementById("month").value =
            latestFeatures.month;

        document.getElementById("day_of_week").value =
            latestFeatures.day_of_week;

        document.getElementById("is_weekend").value =
            latestFeatures.is_weekend ? "Yes" : "No";

        // Update previous electricity demand

        document.getElementById("lag_1").value =
            latestFeatures.lag_1.toFixed(2);

        document.getElementById("lag_24").value =
            latestFeatures.lag_24.toFixed(2);

        document.getElementById("lag_168").value =
            latestFeatures.lag_168.toFixed(2);

        featureStatus.textContent =
            "Selected historical data loaded successfully.";

        // Show actual and predicted comparison later

        predictionChart.data.datasets[0].data = [
            selectedActualDemand,
            0
        ];

        predictionChart.update();

        // Clear previous prediction

        resultBox.classList.add("hidden");

    } catch (error) {

        console.error("Selected feature error:", error);

        latestFeatures = null;
        selectedActualDemand = null;

        featureStatus.textContent = error.message;

        resultBox.classList.add("hidden");

    }

}


// Listen for date and hour changes

document.getElementById("selectedDate").addEventListener(
    "change",
    loadSelectedFeatures
);

document.getElementById("selectedHour").addEventListener(
    "change",
    loadSelectedFeatures
);

/* ==========================================
   4. PREDICT ELECTRICITY DEMAND
========================================== */



form.addEventListener("submit", async function(event) {

    event.preventDefault();

    if (!latestFeatures) {
        alert("Please select a valid date and hour or wait for the latest data.");
        return;
    }

    try {

        predictButton.disabled = true;
        predictButton.textContent = "Predicting...";

        resultBox.classList.add("hidden");

        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(latestFeatures)
        });

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
            throw new Error(data.message || "Prediction failed.");
        }

        const prediction =
            Number(data.predicted_electricity_demand);

        if (!Number.isFinite(prediction)) {
            throw new Error("Invalid prediction received.");
        }

        predictedValue.textContent = prediction.toFixed(2);

        resultBox.classList.remove("hidden");

        const actualDemand =
            selectedActualDemand !== null
                ? selectedActualDemand
                : latestFeatures.lag_1;

        predictionChart.data.datasets[0].data = [
            actualDemand,
            prediction
        ];

        predictionChart.update();

    } catch (error) {

        console.error("Prediction error:", error);

        alert("Prediction Error: " + error.message);

    } finally {

        predictButton.disabled = false;

        predictButton.textContent =
            "⚡ Predict Electricity Demand";

    }

});


/* ==========================================
   5. LOAD 24-HOUR FUTURE FORECAST
========================================== */

async function loadFutureForecast() {

    try {

        forecastStatus.textContent =
            "Loading future forecast...";

        forecastStatus.className = "forecast-status";


        const response = await fetch("/api/forecast");

        const data = await response.json();


        if (!response.ok || data.status !== "success") {

            throw new Error(
                data.message || "Unable to load forecast."
            );

        }


        if (!Array.isArray(data.data) || data.data.length === 0) {

            throw new Error("No forecast data available.");

        }


        // TIMESTAMPS

        const labels = data.data.map(item => {

            return new Date(item.timestamp).toLocaleString(
                "en-IN",
                {
                    day: "2-digit",
                    month: "short",
                    hour: "2-digit",
                    minute: "2-digit",
                    hour12: true
                }
            );

        });


        // PREDICTED VALUES

        const values = data.data.map(item => {

            return Number(item.predicted_demand);

        });


        if (values.some(value => !Number.isFinite(value))) {

            throw new Error(
                "Invalid prediction values in forecast data."
            );

        }


        // UPDATE GRAPH

        futureForecastChart.data.labels = labels;

        futureForecastChart.data.datasets[0].data = values;

        futureForecastChart.update();


        forecastStatus.textContent =
            "Successfully loaded " + values.length +
            " future hourly predictions.";

        forecastStatus.className =
            "forecast-status success";


    } catch (error) {

        console.error("Future forecast error:", error);

        forecastStatus.textContent =
            "Forecast Error: " + error.message;

        forecastStatus.className =
            "forecast-status error";

    }

}


/* ==========================================
   6. MODEL COMPARISON DASHBOARD
========================================== */

async function loadModelComparison() {

    try {

        comparisonStatus.textContent =
            "Loading model comparison results...";

        const response = await fetch("/api/model-comparison");

        const result = await response.json();

        if (!response.ok || result.status !== "success") {

            throw new Error(
                result.message || "Unable to load model results."
            );

        }


        const models = result.data;

        if (!Array.isArray(models) || models.length === 0) {

            throw new Error("No model comparison results found.");

        }


        const linear = models.find(
            model => model.Model === "Linear Regression"
        );

        const forest = models.find(
            model => model.Model === "Random Forest Regression"
        );


        if (!linear || !forest) {

            throw new Error("Required model results are missing.");

        }


        // METRIC CONFIGURATION

        const metrics = [
            {
                key: "MAE",
                id: "mae-best",
                lower: true
            },
            {
                key: "RMSE",
                id: "rmse-best",
                lower: true
            },
            {
                key: "MAPE (%)",
                id: "mape-best",
                lower: true
            },
            {
                key: "R2 Score",
                id: "r2-best",
                lower: false
            }
        ];


        // DISPLAY BEST METRIC VALUES

        metrics.forEach(metric => {

            const first = Number(linear[metric.key]);

            const second = Number(forest[metric.key]);

            const best = metric.lower
                ? Math.min(first, second)
                : Math.max(first, second);

            document.getElementById(metric.id).textContent =
                best.toFixed(3);

        });


        // COMPARISON TABLE

        const tableBody = document.getElementById(
            "comparisonTableBody"
        );

        tableBody.innerHTML = "";


        models.forEach(model => {

            const row = document.createElement("tr");

            const nameCell = document.createElement("td");

            nameCell.textContent = model.Model;

            row.appendChild(nameCell);


            metrics.forEach(metric => {

                const cell = document.createElement("td");

                const currentValue = Number(model[metric.key]);

                const otherModel = models.find(
                    item => item.Model !== model.Model
                );

                const otherValue = Number(
                    otherModel[metric.key]
                );

                cell.textContent = currentValue.toFixed(3);

                const isBest = metric.lower
                    ? currentValue < otherValue
                    : currentValue > otherValue;

                if (isBest) {

                    cell.classList.add("best-value");

                }

                row.appendChild(cell);

            });


            tableBody.appendChild(row);

        });


        // CREATE FOUR CHARTS

        createComparisonChart(
            "maeChart",
            "MAE",
            linear.MAE,
            forest.MAE
        );

        createComparisonChart(
            "rmseChart",
            "RMSE",
            linear.RMSE,
            forest.RMSE
        );

        createComparisonChart(
            "mapeChart",
            "MAPE (%)",
            linear["MAPE (%)"],
            forest["MAPE (%)"]
        );

        createComparisonChart(
            "r2Chart",
            "R² Score",
            linear["R2 Score"],
            forest["R2 Score"]
        );


        // IDENTIFY BEST MODEL

        const bestModel = metrics.every(metric => {

            const first = Number(linear[metric.key]);

            const second = Number(forest[metric.key]);

            return metric.lower
                ? second < first
                : second > first;

        }) ? forest.Model : "Model comparison";


        document.getElementById("best-model-name").textContent =
            bestModel;

        document.getElementById(
            "best-model-description"
        ).textContent =
            "Random Forest has lower MAE, RMSE and MAPE, " +
            "and a higher R² score than Linear Regression. " +
            "It is the better-performing model on this test dataset.";


        comparisonStatus.textContent =
            "Model comparison results loaded successfully.";

        comparisonStatus.className =
            "forecast-status success";


    } catch (error) {

        console.error("Model comparison error:", error);

        comparisonStatus.textContent =
            "Comparison Error: " + error.message;

        comparisonStatus.className =
            "forecast-status error";

        document.getElementById(
            "comparisonTableBody"
        ).innerHTML =
            '<tr><td colspan="5">Unable to load model results.</td></tr>';

    }

}


/* ==========================================
   7. CREATE MODEL COMPARISON CHARTS
========================================== */

function createComparisonChart(
    canvasId,
    metricName,
    linearValue,
    forestValue
) {

    const canvas = document.getElementById(canvasId);

    if (!canvas) {
        return;
    }


    // DESTROY PREVIOUS CHART IF PRESENT

    if (comparisonCharts[canvasId]) {

        comparisonCharts[canvasId].destroy();

    }


    comparisonCharts[canvasId] = new Chart(canvas, {

        type: "bar",

        data: {

            labels: [
                "Linear Regression",
                "Random Forest"
            ],

            datasets: [{

                label: metricName,

                data: [
                    Number(linearValue),
                    Number(forestValue)
                ],

                backgroundColor: [
                    "#3977d5",
                    "#16a34a"
                ],

                borderRadius: 8,

                barThickness: 55

            }]

        },

        options: {

            responsive: true,

            maintainAspectRatio: false,

            plugins: {

                legend: {
                    display: false
                }

            },

            scales: {

                y: {

                    beginAtZero: true,

                    title: {
                        display: true,
                        text: metricName
                    }

                }

            }

        }

    });

}

/* ==========================================
   8. LOAD ALL DASHBOARD DATA
========================================== */

async function initializeDashboard() {

    await Promise.all([
        loadLatestFeatures(),
        loadFutureForecast(),
        loadModelComparison(),
        loadAutomaticForecast()
    ]);

}


// RUN AFTER HTML HAS LOADED

initializeDashboard();