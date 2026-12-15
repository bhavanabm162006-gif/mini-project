const form = document.getElementById("predictionForm");
const result = document.getElementById("result");

const ctx = document.getElementById("predictionChart");

let predictionCount = 0;

// Create live prediction chart

const predictionChart = new Chart(ctx, {

    type: "line",

    data: {

        labels: [],

        datasets: [{

            label: "Predicted Electricity Demand",

            data: [],

            borderColor: "blue",

            backgroundColor: "rgba(0, 123, 255, 0.15)",

            borderWidth: 3,

            tension: 0.3,

            fill: true,

            pointRadius: 5

        }]

    },

    options: {

        responsive: true,

        maintainAspectRatio: true,

        scales: {

            y: {

                title: {

                    display: true,

                    text: "Electricity Demand"

                }

            },

            x: {

                title: {

                    display: true,

                    text: "Prediction Number"

                }

            }

        }

    }

});


// Handle prediction form

form.addEventListener("submit", async function(event) {

    event.preventDefault();

    const data = {

        hour: Number(document.getElementById("hour").value),

        day: Number(document.getElementById("day").value),

        month: Number(document.getElementById("month").value),

        day_of_week: Number(document.getElementById("day_of_week").value),

        demand_lag_1: Number(document.getElementById("demand_lag_1").value),

        demand_lag_2: Number(document.getElementById("demand_lag_2").value),

        demand_lag_4: Number(document.getElementById("demand_lag_4").value),

        demand_rolling_mean: Number(document.getElementById("demand_rolling_mean").value)

    };

    result.textContent = "Predicting...";

    try {

        const response = await fetch(
            "http://127.0.0.1:5000/predict",
            {

                method: "POST",

                headers: {

                    "Content-Type": "application/json"

                },

                body: JSON.stringify(data)

            }
        );

        const output = await response.json();

        if (!response.ok) {

            throw new Error(output.error || "Prediction failed");

        }

        const prediction = Number(
            output.predicted_electricity_demand
        );

        if (!Number.isFinite(prediction)) {

            throw new Error("Invalid prediction received");

        }

        // Display prediction

        result.textContent =
            "Predicted Electricity Demand: " +
            prediction.toFixed(2);


        // Update live graph

        predictionCount++;

        predictionChart.data.labels.push(
            "Prediction " + predictionCount
        );

        predictionChart.data.datasets[0].data.push(
            prediction
        );

        predictionChart.update();

    }

    catch (error) {

        result.textContent = "Error: " + error.message;

    }

});