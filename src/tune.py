"""Search for the best LightGBM settings with Optuna, recording every try in MLflow."""
import mlflow
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.train import EXPERIMENT, MLFLOW_URI, PARAMS, load_and_split, train

N_TRIALS = 30


def main():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    # The 30% final exam stays locked away. We split the 70% learning set again:
    # 80% to learn, 20% practice exam (validation) to compare the settings.
    X_train, _, y_train, _ = load_and_split()
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

    def objective(trial):
        """One try: pick settings, train, return the score on the practice exam."""
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 1000, step=100),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 200),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
            subsample_freq=1, random_state=42, verbose=-1,
        )
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            model = LGBMClassifier(**params).fit(X_fit, y_fit)
            auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
            mlflow.log_params(params)
            mlflow.log_metric("val_auc", auc)
        return auc

    with mlflow.start_run(run_name="optuna-search"):
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS)
        mlflow.log_metric("best_val_auc", study.best_value)

    print("Best practice-exam AUC:", round(study.best_value, 4))
    print("Best settings:", study.best_params)

    # Final step: train once with the best settings and take the real exam (30% test set)
    best = {**PARAMS, **study.best_params}
    print("Final scores on the exam set:", train(best, run_name="lightgbm-tuned"))


if __name__ == "__main__":
    main()