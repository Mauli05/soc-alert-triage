"""Score new incidents: grade probabilities, recommended action and reason codes.

    python -m src.predict --input data/sample/GUIDE_Test.csv --output reports/triage_queue.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import load_evidence
from .policy import TP, decide

READABLE = {
    "te_DetectorId_FalsePositive_mean": "detector's historical false-positive rate",
    "te_DetectorId_TruePositive_mean": "detector's historical true-positive rate",
    "te_DetectorId_TruePositive_max": "most reliable detector involved",
    "te_AlertTitle_FalsePositive_mean": "alert title's historical false-positive rate",
    "te_AlertTitle_TruePositive_mean": "alert title's historical true-positive rate",
    "n_alerts": "number of alerts", "n_categories": "number of distinct tactics/categories",
    "n_verdict_malicious": "evidence with a 'Malicious' verdict", "share_verdict_malicious": "share of malicious verdicts",
    "share_verdict_clean": "share of 'no threats found' verdicts", "night": "started at night",
    "n_entity_types": "variety of entity types", "n_devices": "devices involved", "n_techniques": "ATT&CK techniques",
}


class TriageModel:
    def __init__(self, bundle_path: str | Path = config.BUNDLE_PATH):
        b = joblib.load(bundle_path)
        self.model, self.fz, self.columns = b["model"], b["featurizer"], b["columns"]

    def features(self, evidence: pd.DataFrame) -> pd.DataFrame:
        ev = evidence.copy()
        ev["Timestamp"] = pd.to_datetime(ev["Timestamp"], errors="coerce", utc=True)
        return self.fz.transform(ev).reindex(columns=self.columns, fill_value=0)

    def predict(self, evidence: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
        X = self.features(evidence)
        proba = self.model.predict_proba(X)
        k = proba.shape[1]
        contrib = self.model.predict(X, pred_contrib=True).reshape(len(X), k, -1)[:, :, :-1]
        pred = proba.argmax(1)
        out = X.index.to_frame(index=False)
        for i, g in enumerate(config.GRADES):
            out[f"p_{g}"] = proba[:, i].round(4)
        out["predicted_grade"] = np.array(config.GRADES)[pred]
        out["action"] = decide(proba)
        out["priority_score"] = (proba[:, TP] * 100).round(1)
        reasons = []
        for r in range(len(X)):
            c = contrib[r, pred[r]]
            idx = np.argsort(-c)[:top_n]
            reasons.append("; ".join(f"{READABLE.get(X.columns[j], X.columns[j])}={X.iat[r, j]:.3g}" for j in idx))
        out["reasons"] = reasons
        return out.sort_values("priority_score", ascending=False).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(config.TEST_CSV))
    ap.add_argument("--output", default=str(config.REPORTS_DIR / "triage_queue.csv"))
    ap.add_argument("--nrows", type=int, default=None)
    args = ap.parse_args()
    ev = load_evidence(args.input, args.nrows)
    q = TriageModel().predict(ev.drop(columns=[config.TARGET], errors="ignore"))
    q.to_csv(args.output, index=False)
    print(q["action"].value_counts().to_string())
    print(q.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
