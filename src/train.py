"""
train.py — Stage 3: train a baseline + advanced model, track with MLflow,
register and promote the best. Imported by Model_Development_and_Tracking.ipynb.

Run:  python -m src.train
"""
import json

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as cfg
from src import data_prep as dp
from src.evaluate import compute_metrics

N_REFERENCE_ROWS = 2000


def _log_run(run_name, pipe, X_train, y_train, X_val, y_val, params):
    with mlflow.start_run(run_name=run_name) as run:
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, val_prob)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, artifact_path="model")
        return pipe, metrics, run.info.run_id


def train_and_log():
    X_train, X_val, X_test, y_train, y_val, y_test = dp.get_splits()
    numeric, categorical = dp.get_feature_lists(X_train)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.MLFLOW_EXPERIMENT)

    logreg_pipe = Pipeline([
        ("preprocess", dp.build_preprocessor(numeric, categorical)),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000,
                                    random_state=cfg.RANDOM_STATE)),
    ])
    xgb_pipe = Pipeline([
        ("preprocess", dp.build_preprocessor(numeric, categorical)),
        ("clf", XGBClassifier(scale_pos_weight=scale_pos_weight, **cfg.XGB_PARAMS)),
    ])

    logreg_pipe, logreg_metrics, logreg_run_id = _log_run(
        "logistic_regression_baseline", logreg_pipe, X_train, y_train, X_val, y_val,
        params={"model_type": "LogisticRegression", "class_weight": "balanced", "max_iter": 1000},
    )
    xgb_pipe, xgb_metrics, xgb_run_id = _log_run(
        "xgboost_advanced", xgb_pipe, X_train, y_train, X_val, y_val,
        params={"model_type": "XGBClassifier", "scale_pos_weight": round(float(scale_pos_weight), 4),
                **cfg.XGB_PARAMS},
    )

    candidates = [
        ("logistic_regression_baseline", logreg_pipe, logreg_metrics, logreg_run_id),
        ("xgboost_advanced", xgb_pipe, xgb_metrics, xgb_run_id),
    ]
    best_name, best_pipe, best_val_metrics, best_run_id = max(candidates, key=lambda c: c[2]["roc_auc"])

    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob)
    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    model_uri = f"runs:/{best_run_id}/model"
    registered = mlflow.register_model(model_uri, cfg.REGISTERED_MODEL)
    client = MlflowClient()
    client.set_registered_model_alias(cfg.REGISTERED_MODEL, "production", registered.version)

    joblib.dump(best_pipe, cfg.ARTIFACT_DIR / "best_model.pkl")
    (cfg.ARTIFACT_DIR / "input_columns.json").write_text(json.dumps(list(X_train.columns), indent=2))
    X_train.sample(min(N_REFERENCE_ROWS, len(X_train)), random_state=cfg.RANDOM_STATE) \
        .to_csv(cfg.ARTIFACT_DIR / "reference_sample.csv", index=False)

    metrics_payload = {
        "best_model": best_name,
        "registered_version": registered.version,
        "validation": {"logistic_regression_baseline": logreg_metrics, "xgboost_advanced": xgb_metrics},
        "test": test_metrics,
    }
    (cfg.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    return best_name, test_metrics


if __name__ == "__main__":
    name, metrics = train_and_log()
    print(f"best model: {name}")
    print(json.dumps(metrics, indent=2))
