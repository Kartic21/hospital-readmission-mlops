"""
retrain.py (STARTER) — Stage 4.5: multi-signal retraining trigger + workflow.

Run:  python -m src.retrain
"""
import json
from datetime import datetime, timezone

import config as cfg
from src.train import train_and_log

PSI_THRESHOLD = 0.20            # representative example for instruction
DRIFT_SHARE_THRESHOLD = 0.30   # representative example for instruction


def decide(summary):
    """Return a list of human-readable reasons if any retraining trigger fires.
    An empty list means no retraining is needed."""
    reasons = []
    psi = summary.get("prediction_psi")
    if psi is not None and psi > PSI_THRESHOLD:
        reasons.append(f"prediction PSI {psi:.3f} > {PSI_THRESHOLD}")

    share = summary.get("share_drifted")
    if share is not None and share > DRIFT_SHARE_THRESHOLD:
        reasons.append(f"drifted feature share {share:.3f} > {DRIFT_SHARE_THRESHOLD}")

    if summary.get("dataset_drift"):
        reasons.append("Evidently flagged dataset-level drift")

    return reasons


def run_retraining_workflow():
    summary = json.loads((cfg.ARTIFACT_DIR / "drift_summary.json").read_text())
    reasons = decide(summary)

    decision = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "triggered": bool(reasons),
        "reasons": reasons,
        "drift_summary": summary,
    }

    if reasons:
        best_name, test_metrics = train_and_log()
        decision["retrained_model"] = best_name
        decision["new_test_metrics"] = test_metrics

    (cfg.ARTIFACT_DIR / "retraining_decision.json").write_text(json.dumps(decision, indent=2))
    return decision


if __name__ == "__main__":
    result = run_retraining_workflow()
    print(json.dumps(result, indent=2))
