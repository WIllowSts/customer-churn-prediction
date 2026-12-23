from pathlib import Path

import joblib
import pandas as pd


# Define project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data" / "processed"


# Load saved model and preprocessing objects
model = joblib.load(MODEL_DIR / "xgboost_churn_model.pkl")
preprocessor = joblib.load(DATA_DIR / "preprocessor.pkl")
threshold = joblib.load(MODEL_DIR / "classification_threshold.pkl")


def predict_churn(customer_data):

    customer_df = pd.DataFrame([customer_data])
    customer_processed = preprocessor.transform(customer_df)
    churn_probability = model.predict_proba(customer_processed)[0, 1]
    prediction = "Yes" if churn_probability >= threshold else "No"

    return {
        "churn_probability": round(float(churn_probability), 4),
        "churn_prediction": prediction
    }