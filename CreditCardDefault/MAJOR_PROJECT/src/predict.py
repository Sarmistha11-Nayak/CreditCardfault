"""Prediction module — load model + scaler and predict for new input."""

import os
import sys
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.utils import load_results, MODEL_DIR

MODEL_PATH  = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")


def load_model_and_scaler():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict(input_dict: dict) -> dict:
    model, scaler = load_model_and_scaler()
    results       = load_results()
    feature_names = results.get("feature_names", list(input_dict.keys()))

    row_df = pd.DataFrame([input_dict])
    # Auto-engineer behavioural features if raw input was provided
    if any(col not in row_df.columns for col in results.get("engineered_features", [])):
        from src.data_preprocessing import recode_categories, engineer_features
        row_df = recode_categories(row_df)
        row_df = engineer_features(row_df)

    row_df = row_df.drop(columns=["default payment next month", "ID"], errors="ignore")
    row_df = row_df[feature_names]

    scaled = scaler.transform(row_df)
    # Pass as DataFrame to keep feature names and suppress sklearn warning
    scaled_df = pd.DataFrame(scaled, columns=feature_names)

    pred  = int(model.predict(scaled_df)[0])
    prob  = float(model.predict_proba(scaled_df)[0][1]) if hasattr(model, "predict_proba") else None

    label      = "DEFAULT" if pred == 1 else "NO DEFAULT"
    confidence = "High" if prob is not None and (prob > 0.7 or prob < 0.3) else "Moderate"

    return {"prediction": pred, "probability": prob, "label": label, "confidence": confidence}


if __name__ == "__main__":
    from src.data_preprocessing import load_data
    df     = load_data()
    df     = df.drop(columns=["ID", "default payment next month"], errors="ignore")
    sample = {k: int(v) for k, v in df.median().to_dict().items()}
    result = predict(sample)
    print("Prediction:", result["label"])
    if result["probability"] is not None:
        print(f"Default probability: {result['probability']:.4f} ({result['confidence']} confidence)")
