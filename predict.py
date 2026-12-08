from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fraud_detection_model.joblib"
INFO_PATH = ROOT / "models" / "model_info.json"

def main():
    if not MODEL_PATH.exists():
        print("Model not found. Run: python train.py")
        return

    import json
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)

    model = joblib.load(MODEL_PATH)
    sample = pd.DataFrame([{
        "transaction_amount": 850.00,
        "transaction_hour": 2,
        "distance_from_home": 75.0,
        "distance_from_last_transaction": 48.0,
        "ratio_to_median_purchase_price": 4.8,
        "repeat_retailer": 0,
        "used_chip": 0,
        "used_pin_number": 0,
        "online_order": 1
    }])[info["features"]]

    probability = model.predict_proba(sample)[0, 1]
    label = "Potentially Fraudulent" if probability >= info["threshold"] else "Likely Legitimate"
    print(f"Fraud risk probability: {probability:.2%}")
    print(f"Prediction: {label}")
    print("Note: Demonstration prediction using synthetic data.")

if __name__ == "__main__":
    main()
