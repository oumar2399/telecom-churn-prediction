"""Train the churn model, check its score on unseen customers, and save it."""
import json

import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import PROJECT_ROOT, load_raw_data
from src.features import TARGET, prepare

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# All the model settings in one place, easy to find and change
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=42, verbose=-1)


def train() -> dict:
    """Run the full training: load, prepare, split, fit, score, save."""
    data = prepare(load_raw_data())
    X = data.drop(columns=TARGET)
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)

    model = LGBMClassifier(**PARAMS)
    model.fit(X_train, y_train)

    risk = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, risk > 0.5), 4),
        "auc": round(roc_auc_score(y_test, risk), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    results = train()
    print("Model saved to:", MODEL_PATH)
    print("Scores on unseen customers:", results)