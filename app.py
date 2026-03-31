from flask import Flask, render_template, request, jsonify
import joblib
import requests
import numpy as np

app = Flask(__name__)

# Load trained model and label encoder
model = joblib.load("crop_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# OpenWeather API Key
API_KEY = "66eef9e4f54469b54d41e0c7a30cd999"


@app.route("/", methods=["GET", "POST"])
def home():
    crop = None
    error = None

    # To preserve entered values after submission
    form_data = {
        "city": "",
        "N": "",
        "P": "",
        "K": "",
        "temperature": "",
        "humidity": "",
        "ph": "",
        "rainfall": ""
    }

    if request.method == "POST":
        try:
            city = request.form.get("city", "").strip()

            form_data["city"] = city
            form_data["N"] = request.form.get("N", "").strip()
            form_data["P"] = request.form.get("P", "").strip()
            form_data["K"] = request.form.get("K", "").strip()
            form_data["temperature"] = request.form.get("temperature", "").strip()
            form_data["humidity"] = request.form.get("humidity", "").strip()
            form_data["ph"] = request.form.get("ph", "").strip()
            form_data["rainfall"] = request.form.get("rainfall", "").strip()

            # Soil inputs
            N = float(form_data["N"])
            P = float(form_data["P"])
            K = float(form_data["K"])
            ph = float(form_data["ph"])

            # Weather inputs
            temperature = float(form_data["temperature"])
            humidity = float(form_data["humidity"])
            rainfall = float(form_data["rainfall"])

            # If city is entered, try auto-fetching weather
            if city:
                url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
                response = requests.get(url, timeout=10)
                data = response.json()

                if data.get("cod") == 200:
                    temperature = data["main"]["temp"]
                    humidity = data["main"]["humidity"]

                    # Rain might not be present
                    rainfall = data.get("rain", {}).get("1h", rainfall)

                    # Update visible values after prediction
                    form_data["temperature"] = str(temperature)
                    form_data["humidity"] = str(humidity)
                    form_data["rainfall"] = str(rainfall)

            # Model input
            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

            prediction = model.predict(features)
            crop = label_encoder.inverse_transform(prediction)[0].lower()

        except ValueError:
            error = "Please enter valid numeric values in all required fields."
        except Exception as e:
            error = f"Something went wrong: {str(e)}"

    return render_template("index.html", crop=crop, error=error, form_data=form_data)


@app.route("/get_weather", methods=["GET"])
def get_weather():
    city = request.args.get("city", "").strip()

    if not city:
        return jsonify({"error": "City is required"}), 400

    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url, timeout=10)
        data = response.json()

        if data.get("cod") != 200:
            return jsonify({"error": "City not found"}), 404

        temperature = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        rainfall = data.get("rain", {}).get("1h", 0)

        return jsonify({
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall
        })

    except Exception:
        return jsonify({"error": "Unable to fetch weather data"}), 500


if __name__ == "__main__":
    app.run(debug=True)