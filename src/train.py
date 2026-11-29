"""Train the churn model, check its score on unseen customers, and save it."""
import json

import joblib
import mlflow
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data import PROJECT_ROOT, load_raw_data
from src.features import TARGET, prepare

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

MLFLOW_URI = "sqlite:///" + (PROJECT_ROOT / "mlflow.db").as_posix()
EXPERIMENT = "churn-model"

# Best settings found by Optuna (see the "optuna-search" run in MLflow)
PARAMS = dict(n_estimators=1000, learning_rate=0.014, num_leaves=45,
              min_child_samples=99, subsample=0.94, subsample_freq=1,
              colsample_bytree=0.43, random_state=42, verbose=-1)

def load_and_split():
    """Load and prepare the data, then split it: 70% to learn, 30% for the final exam."""
    data = prepare(load_raw_data())
    X = data.drop(columns=TARGET)
    y = data[TARGET]
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

def train(params: dict = PARAMS, run_name: str = "lightgbm") -> dict:
    """Run the full training: load, prepare, split, fit, score, save, record."""
    mlflow.set_tracking_uri(MLFLOW_URI) 
    mlflow.set_experiment(EXPERIMENT)    

    # data = prepare(load_raw_data())
    # X = data.drop(columns=TARGET)
    # y = data[TARGET]
    # X_train, X_test, y_train, y_test = train_test_split(
    #     X, y, test_size=0.3, random_state=42, stratify=y)
    X_train, X_test, y_train, y_test = load_and_split()

    with mlflow.start_run(run_name=run_name): 
        mlflow.log_params(params)            

        model = LGBMClassifier(**params)
        model.fit(X_train, y_train)

        risk = model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": round(accuracy_score(y_test, risk > 0.5), 4),
            "auc": round(roc_auc_score(y_test, risk), 4),
        }
        mlflow.log_metrics(metrics)                     
        mlflow.lightgbm.log_model(model, name="model")  

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    results = train()
    print("Model saved to:", MODEL_PATH)
    print("Scores on unseen customers:", results)