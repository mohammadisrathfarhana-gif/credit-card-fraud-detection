from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

def generate_transactions(n=12000, seed=42):
    rng = np.random.default_rng(seed)

    amount = np.clip(rng.lognormal(mean=3.2, sigma=1.0, size=n), 1, 2500)
    hour = rng.integers(0, 24, n)
    distance_home = np.clip(rng.gamma(2.0, 12.0, n), 0, 250)
    distance_last = np.clip(rng.gamma(1.8, 8.0, n), 0, 200)
    ratio_median = np.clip(rng.lognormal(mean=0.0, sigma=0.8, size=n), 0.05, 15)
    repeat_retailer = rng.integers(0, 2, n)
    used_chip = rng.integers(0, 2, n)
    used_pin = rng.integers(0, 2, n)
    online_order = rng.integers(0, 2, n)

    # Synthetic risk pattern: unusual time, location, amount and online activity
    risk = (
        0.9 * (hour <= 4)
        + 1.0 * (distance_home > 45)
        + 0.8 * (distance_last > 30)
        + 1.0 * (ratio_median > 3.0)
        + 0.7 * (amount > 500)
        + 0.8 * online_order
        - 0.8 * used_pin
        - 0.4 * used_chip
        - 0.3 * repeat_retailer
    )
    probability = 1 / (1 + np.exp(-(risk - 3.2)))
    # Keep fraud uncommon, while retaining enough examples for model training.
    probability = np.clip(probability, 0.005, 0.35)
    is_fraud = rng.binomial(1, probability)

    df = pd.DataFrame({
        "transaction_amount": amount.round(2),
        "transaction_hour": hour,
        "distance_from_home": distance_home.round(2),
        "distance_from_last_transaction": distance_last.round(2),
        "ratio_to_median_purchase_price": ratio_median.round(3),
        "repeat_retailer": repeat_retailer,
        "used_chip": used_chip,
        "used_pin_number": used_pin,
        "online_order": online_order,
        "is_fraud": is_fraud
    })
    return df

if __name__ == "__main__":
    df = generate_transactions()
    output = DATA_DIR / "credit_card_transactions.csv"
    df.to_csv(output, index=False)
    print(f"Dataset created: {output}")
    print(f"Rows: {len(df)}")
    print(f"Fraud transactions: {int(df['is_fraud'].sum())}")
    print(f"Legitimate transactions: {int((df['is_fraud'] == 0).sum())}")
