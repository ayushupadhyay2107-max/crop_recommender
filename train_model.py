import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
(BASE_DIR / "model").mkdir(exist_ok=True)
(BASE_DIR / "images").mkdir(exist_ok=True)

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# ---- 1. Load data (CSV folder mein hi hai) ----
CSV_PATH = BASE_DIR / "Crop_recommendation.csv"
if not CSV_PATH.exists():
    raise FileNotFoundError(f"File nahi mili: {CSV_PATH}")

print("Reading file:", CSV_PATH.name)
df = pd.read_csv(CSV_PATH)
print("Dataset shape:", df.shape)

X, y = df[FEATURES], df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- 2. Compare models ----
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

cv_scores = {}
for name, candidate in models.items():
    score = cross_val_score(candidate, X_train, y_train, cv=5).mean()
    cv_scores[name] = round(score * 100, 2)
    print(f"{name}: CV accuracy = {score:.4f}")

best_name = max(cv_scores, key=cv_scores.get)
best_model = models[best_name]
print("Best model:", best_name)

# ---- 3. Train & evaluate ----
best_model.fit(X_train, y_train)
pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, pred)
print("Test accuracy:", test_acc)
print(classification_report(y_test, pred))

# ---- 4. Confusion matrix ----
fig, ax = plt.subplots(figsize=(12, 10))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred, ax=ax, xticks_rotation=90, colorbar=False
)
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig(BASE_DIR / "images" / "confusion_matrix.png", dpi=120)
plt.close()

# ---- 5. Feature importance ----
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
pd.Series(rf.feature_importances_, index=FEATURES).sort_values().plot(kind="barh")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig(BASE_DIR / "images" / "feature_importance.png", dpi=120)
plt.close()

# ---- 6. Save ----
joblib.dump(best_model, BASE_DIR / "model" / "crop_model.pkl")
with open(BASE_DIR / "model" / "metrics.json", "w") as f:
    json.dump(
        {
            "model": best_name,
            "test_accuracy": round(test_acc * 100, 2),
            "cv_scores": cv_scores,
        },
        f,
        indent=2,
    )
print("Model and metrics saved.")