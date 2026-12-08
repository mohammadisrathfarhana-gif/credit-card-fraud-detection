from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fraud_detection_model.joblib"
INFO_PATH = ROOT / "models" / "model_info.json"
DATA_PATH = ROOT / "data" / "credit_card_transactions.csv"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detection")
st.caption("Machine Learning demonstration using synthetic transaction data.")

if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error("Trained model not found. Run `python src/generate_data.py` and `python train.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)
    return joblib.load(MODEL_PATH), info

model, info = load_model()
threshold = float(info["threshold"])
features = info["features"]

overview, single, batch, evaluation = st.tabs([
    "Dataset Overview", "Single Transaction", "Batch Prediction", "Model Evaluation"
])

with overview:
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total transactions", f"{len(df):,}")
        c2.metric("Fraud transactions", f"{int(df.is_fraud.sum()):,}")
        c3.metric("Fraud percentage", f"{df.is_fraud.mean() * 100:.2f}%")
        st.subheader("Transaction dataset preview")
        st.dataframe(df.head(10), use_container_width=True)
        st.subheader("Class distribution")
        st.bar_chart(df["is_fraud"].value_counts().rename(index={0: "Legitimate", 1: "Fraud"}))
    else:
        st.info("Dataset CSV not found.")

with single:
    st.subheader("Enter transaction details")
    col1, col2, col3 = st.columns(3)
    with col1:
        amount = st.number_input("Transaction amount", min_value=1.0, max_value=10000.0, value=850.0)
        hour = st.slider("Transaction hour", 0, 23, 2)
        distance_home = st.number_input("Distance from home", min_value=0.0, max_value=500.0, value=75.0)
    with col2:
        distance_last = st.number_input("Distance from last transaction", min_value=0.0, max_value=500.0, value=48.0)
        ratio = st.number_input("Ratio to median purchase price", min_value=0.05, max_value=30.0, value=4.8)
        repeat = st.selectbox("Repeat retailer?", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with col3:
        chip = st.selectbox("Used chip?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        pin = st.selectbox("Used PIN?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        online = st.selectbox("Online order?", [0, 1], format_func=lambda x: "Yes" if x else "No")

    if st.button("Check Transaction", type="primary"):
        row = pd.DataFrame([{
            "transaction_amount": amount,
            "transaction_hour": hour,
            "distance_from_home": distance_home,
            "distance_from_last_transaction": distance_last,
            "ratio_to_median_purchase_price": ratio,
            "repeat_retailer": repeat,
            "used_chip": chip,
            "used_pin_number": pin,
            "online_order": online
        }])[features]
        probability = float(model.predict_proba(row)[0, 1])
        st.metric("Estimated fraud risk", f"{probability:.1%}")
        if probability >= threshold:
            st.error("Potentially fraudulent transaction — review required.")
        else:
            st.success("Likely legitimate transaction.")
        st.caption(f"Demo threshold: {threshold:.2f}. This is not a real banking decision.")

with batch:
    st.subheader("Upload a CSV for batch prediction")
    st.write("Your CSV must contain these columns:")
    st.code(", ".join(features))
    uploaded = st.file_uploader("Choose transaction CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in features if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            probs = model.predict_proba(batch_df[features])[:, 1]
            output = batch_df.copy()
            output["fraud_risk_probability"] = probs
            output["prediction"] = (probs >= threshold).astype(int)
            output["prediction_label"] = output["prediction"].map({
                0: "Likely Legitimate", 1: "Potentially Fraudulent"
            })
            st.dataframe(output, use_container_width=True)
            st.download_button(
                "Download predictions CSV",
                output.to_csv(index=False).encode("utf-8"),
                "fraud_predictions.csv",
                "text/csv"
            )

with evaluation:
    metrics_path = REPORTS / "model_metrics.csv"
    if metrics_path.exists():
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(metrics_path), use_container_width=True)
    for image_name in ["confusion_matrix.png", "feature_importance.png"]:
        image_path = REPORTS / image_name
        if image_path.exists():
            st.image(str(image_path), caption=image_name.replace("_", " ").title(), use_container_width=True)

st.divider()
st.caption("Educational project. Data is synthetic and predictions are not suitable for real financial decisions.")
