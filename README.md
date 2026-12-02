# Crop Recommendation System

A machine learning web app that recommends the best crop for a location. Enter a city, and the app fetches live weather data, combines it with optional soil values, and predicts the top 3 suitable crops with confidence scores.

![App screenshot](images/app_screenshot.png)

## Features
- Location-based prediction: temperature, humidity and rainfall are fetched automatically (Open-Meteo API, no API key needed)
- Optional soil inputs (N, P, K, pH) with sensible defaults
- Top 3 crop suggestions with confidence percentages
- Prediction history stored in SQLite
- Input validation and clear error messages
- Responsive interface

## Tech Stack
Python, Flask, scikit-learn, pandas, SQLite, Open-Meteo API

## Machine Learning
- Dataset: Crop Recommendation Dataset (Kaggle), 2200 rows, 22 crops, 7 features (N, P, K, temperature, humidity, pH, rainfall)
- Three models compared with 5-fold cross validation: Decision Tree, KNN, Random Forest
- Best model: Random Forest with 99.5% test accuracy (99.3% cross-validation accuracy)

![Confusion Matrix](images/confusion_matrix.png)
![Feature Importance](images/feature_importance.png)

## Project Structure
```
app.py                    Flask application
train_model.py            Model training and evaluation
Crop_recommendation.csv   Dataset
model/                    Trained model and metrics
templates/                HTML template
images/                   Charts and screenshots
```

## Run Locally
```bash
git clone https://github.com/ayushupadhyay2107-max/crop-recommender.git
cd crop-recommender
pip install -r requirements.txt
python train_model.py
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## Limitations
- Soil nutrients (N, P, K) and pH cannot be derived from a location. They come from a soil test, so default averages are used when they are not provided.
- Temperature and humidity are current readings, so results can change with the season.

## Future Improvements
- Soil data lookup by region
- Seasonal weather averages instead of current readings
- Multi-language support