"""Turn probabilities into SOC actions and measure the business impact."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

FP, BP, TP = 0, 1, 2


def decide(proba: np.ndarray, close_thr: float = config.AUTO_CLOSE_FP_PROB,
           escalate_thr: float = config.ESCALATE_TP_PROB) -> np.ndarray:
    action = np.full(len(proba), "normal queue", dtype=object)
    action[proba[:, TP] >= escalate_thr] = "escalate (top of queue)"
    action[proba[:, FP] >= close_thr] = "suggest closure (1-click confirm)"
    return action


def simulate(proba: np.ndarray, y: np.ndarray, thresholds=(0.7, 0.8, 0.9, 0.95, 0.98),
             minutes_per_incident: float = 15.0) -> pd.DataFrame:
    """What happens if incidents with P(FalsePositive) >= t are suggested for closure?"""
    rows = []
    for t in thresholds:
        close = proba[:, FP] >= t
        rows.append({
            "fp_threshold": t,
            "share_suggested_for_closure": float(close.mean()),
            "true_fp_among_closed": float((y[close] == FP).mean()) if close.any() else None,
            "true_positives_wrongly_closed": int(((y == TP) & close).sum()),
            "tp_miss_rate": float(((y == TP) & close).sum() / max((y == TP).sum(), 1)),
            "analyst_hours_saved": round(close.sum() * minutes_per_incident / 60, 1),
        })
    return pd.DataFrame(rows)
