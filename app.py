import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import requests
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Used when the user leaves soil fields empty (approx. dataset averages)
DEFAULTS = {"N": 50, "P": 53, "K": 48, "ph": 6.5}
LIMITS = {"N": (0, 300), "P": (0, 300), "K": (0, 300), "ph": (0, 14)}
LABELS = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "ph": "pH"}

model = joblib.load(BASE_DIR / "model" / "crop_model.pkl")
metrics_file = BASE_DIR / "model" / "metrics.json"
METRICS = json.loads(metrics_file.read_text()) if metrics_file.exists() else None


# ---------- Database ----------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            city TEXT,
            N REAL, P REAL, K REAL,
            temperature REAL, humidity REAL, ph REAL, rainfall REAL,
            crop TEXT,
            confidence REAL,
            time TEXT
        )
        """
    )
    conn.commit()
    conn.close()


# ---------- Weather (Open-Meteo, no API key needed) ----------
def get_weather(city):
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
        timeout=10,
    ).json()
    if "results" not in geo:
        return None
    place = geo["results"][0]
    lat, lon = place["latitude"], place["longitude"]

    current = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m",
        },
        timeout=10,
    ).json()["current"]

    end = datetime.now() - timedelta(days=7)
    start = end - timedelta(days=364)
    archive = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
            "daily": "precipitation_sum",
            "timezone": "auto",
        },
        timeout=20,
    ).json()
    rain_days = [r for r in archive["daily"]["precipitation_sum"] if r is not None]
    monthly_rain = sum(rain_days) / 12

    parts = [place["name"], place.get("admin1"), place.get("country")]
    return {
        "place": ", ".join(p for p in parts if p),
        "temperature": round(current["temperature_2m"], 1),
        "humidity": round(current["relative_humidity_2m"], 1),
        "rainfall": round(monthly_rain, 1),
    }


# ---------- Soil input handling ----------
def parse_soil(form):
    soil, defaults_used = {}, []
    for key in ["N", "P", "K", "ph"]:
        raw = form.get(key, "").strip()
        if not raw:
            soil[key] = DEFAULTS[key]
            defaults_used.append(LABELS[key])
            continue
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{LABELS[key]} must be a number.")
        low, high = LIMITS[key]
        if not low <= value <= high:
            raise ValueError(f"{LABELS[key]} must be between {low} and {high}.")
        soil[key] = value
    return soil, defaults_used


# ---------- Routes ----------
@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    form = request.form if request.method == "POST" else {}

    if request.method == "POST":
        city = request.form.get("city", "").strip()
        try:
            if not city:
                raise ValueError("Please enter a city or area name.")
            soil, defaults_used = parse_soil(request.form)
            weather = get_weather(city)
            if weather is None:
                raise ValueError(
                    f'Could not find a place named "{city}". Check the spelling and try again.'
                )

            row = pd.DataFrame(
                [[
                    soil["N"], soil["P"], soil["K"],
                    weather["temperature"], weather["humidity"],
                    soil["ph"], weather["rainfall"],
                ]],
                columns=FEATURES,
            )
            probs = model.predict_proba(row)[0]
            top_idx = probs.argsort()[::-1][:3]
            top3 = [(str(model.classes_[i]), round(float(probs[i]) * 100, 1)) for i in top_idx]

            result = {
                "crop": top3[0][0],
                "confidence": top3[0][1],
                "top3": top3,
                "weather": weather,
                "soil": soil,
                "defaults_used": defaults_used,
            }

            conn = get_db()
            conn.execute(
                """INSERT INTO predictions
                   (city, N, P, K, temperature, humidity, ph, rainfall, crop, confidence, time)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    weather["place"], soil["N"], soil["P"], soil["K"],
                    weather["temperature"], weather["humidity"], soil["ph"],
                    weather["rainfall"], top3[0][0], top3[0][1],
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                ),
            )
            conn.commit()
            conn.close()

        except ValueError as e:
            error = str(e)
        except requests.exceptions.RequestException:
            error = "Could not reach the weather service. Check your internet connection and try again."
        except KeyError:
            error = "Weather data is not available for this location right now. Try another city."

    conn = get_db()
    history = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 8").fetchall()
    conn.close()

    return render_template(
        "index.html", result=result, error=error, history=history, form=form, metrics=METRICS
    )


init_db()

if __name__ == "__main__":
    app.run(debug=True)