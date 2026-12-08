from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "credit_card_transactions.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGET = "is_fraud"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset not found. Run: python src/generate_data.py")

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = list(X.columns)
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features)
        ]
    )

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

    results = []
    best_name, best_model, best_f1 = None, None, -1

    for name, classifier in candidates.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", classifier)
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        # Lowering the threshold can improve fraud recall. This threshold is
        # a demonstration choice and should be tuned for real business costs.
        predictions = (probabilities >= 0.35).astype(int)

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "pr_auc": average_precision_score(y_test, probabilities)
        }
        results.append(metrics)
        print(f"\n{name}")
        for key, value in metrics.items():
            if key != "model":
                print(f"{key}: {value:.4f}")
        print(classification_report(y_test, predictions, zero_division=0))

        if metrics["f1_score"] > best_f1:
            best_name, best_model, best_f1 = name, pipeline, metrics["f1_score"]
            best_probabilities = probabilities
            best_predictions = predictions

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    results_df.to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    joblib.dump(best_model, MODEL_DIR / "fraud_detection_model.joblib")

    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_name": best_name,
            "threshold": 0.35,
            "features": list(X.columns),
            "target": TARGET,
            "data_type": "synthetic"
        }, f, indent=4)

    cm = confusion_matrix(y_test, best_predictions)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Legitimate", "Fraud"]
    )
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # Feature importance is available for the tree-based models.
    tree_model = best_model.named_steps["classifier"]
    if hasattr(tree_model, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": X.columns,
            "importance": tree_model.feature_importances_
        }).sort_values("importance", ascending=True)
        importance.to_csv(REPORT_DIR / "feature_importance.csv", index=False)
        plt.figure(figsize=(8, 5))
        plt.barh(importance["feature"], importance["importance"])
        plt.xlabel("Importance")
        plt.title("Feature Importance")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
        plt.close()

    print("\nMODEL TRAINING COMPLETED")
    print(f"Best model: {best_name}")
    print(f"Saved model: {MODEL_DIR / 'fraud_detection_model.joblib'}")
    print(f"Reports folder: {REPORT_DIR}")

if __name__ == "__main__":
    main()
