"""
monitoring.py — Stage 4.4: data + prediction drift monitoring.
Compares a production 'current' batch against the saved training reference.

Run:  python -m src.monitoring
"""
import json

import joblib
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

import config as cfg

DATASET_DRIFT_SHARE = 0.5   # Evidently's own default threshold for "dataset drift"
PSI_BINS = 10


def _psi(reference, current, bins=PSI_BINS):
    """Population Stability Index between two score distributions, binned on
    reference quantiles (open-ended outer edges so out-of-range scores still count)."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / len(reference), 1e-4, None)
    cur_pct = np.clip(cur_counts / len(current), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def run_monitoring():
    reference = pd.read_csv(cfg.ARTIFACT_DIR / "reference_sample.csv")
    current = pd.read_csv(cfg.ARTIFACT_DIR / "current_batch.csv")

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=current)
    snapshot.save_html(str(cfg.ARTIFACT_DIR / "drift_report.html"))

    # metrics[0] is the DriftedColumnsCount aggregate; one ValueDrift metric follows per column
    metrics = snapshot.dict()["metrics"]
    drifted_count = metrics[0]["value"]["count"]
    number_of_columns = len(metrics) - 1
    share_drifted = drifted_count / number_of_columns
    dataset_drift = share_drifted >= DATASET_DRIFT_SHARE

    model = joblib.load(cfg.ARTIFACT_DIR / "best_model.pkl")
    input_columns = json.loads((cfg.ARTIFACT_DIR / "input_columns.json").read_text())
    ref_scores = model.predict_proba(reference[input_columns])[:, 1]
    cur_scores = model.predict_proba(current[input_columns])[:, 1]
    prediction_psi = _psi(ref_scores, cur_scores)

    summary = {
        "number_of_columns": number_of_columns,
        "number_of_drifted_columns": int(round(drifted_count)),
        "share_drifted": round(float(share_drifted), 4),
        "dataset_drift": bool(dataset_drift),
        "prediction_psi": round(float(prediction_psi), 4),
    }
    (cfg.ARTIFACT_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run_monitoring(), indent=2))
