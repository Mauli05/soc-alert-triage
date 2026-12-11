"""Train the incident-triage model.

    python -m src.train                                                   # bundled sample
    python -m src.train --train data/raw/GUIDE_Train.csv --test data/raw/GUIDE_Test.csv --nrows 3000000
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from . import config  # noqa: E402
from .features import IncidentFeaturizer, incident_labels, load_evidence  # noqa: E402
from .policy import simulate  # noqa: E402

log = logging.getLogger("triage.train")


def make_model(n_estimators=300, class_weight=None) -> lgb.LGBMClassifier:
    """class_weight=None keeps probabilities calibrated for the threshold policy
    ("balanced" weights inflate minority-class probabilities)."""
    return lgb.LGBMClassifier(objective="multiclass", n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                              class_weight=class_weight, random_state=config.RANDOM_STATE, verbose=-1)


def run(train_csv=config.TRAIN_CSV, test_csv=config.TEST_CSV, nrows=None, n_estimators=300,
        out_bundle=config.BUNDLE_PATH) -> dict:
    t0 = time.time()
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    ev_tr = load_evidence(train_csv, nrows)
    fz = IncidentFeaturizer()
    X = fz.fit_transform_oof(ev_tr)
    y = incident_labels(ev_tr).loc[X.index].to_numpy()
    groups = X.index.get_level_values("OrgId")
    log.info("training matrix: %d incidents x %d features", *X.shape)

    # cross-validation grouped by organisation (generalise to unseen tenants)
    cv = []
    for tr, va in GroupKFold(n_splits=config.N_FOLDS).split(X, y, groups):
        m = make_model(n_estimators // 2).fit(X.iloc[tr], y[tr])
        cv.append(f1_score(y[va], m.predict(X.iloc[va]), average="macro"))
    log.info("GroupKFold(OrgId) macro-F1: %.4f ± %.4f", np.mean(cv), np.std(cv))

    model = make_model(n_estimators).fit(X, y)
    metrics = {"cv_macro_f1_mean": float(np.mean(cv)), "cv_macro_f1_std": float(np.std(cv)),
               "n_train_incidents": int(len(X)), "n_features": int(X.shape[1])}

    if test_csv:
        ev_te = load_evidence(test_csv, nrows)
        Xt = fz.transform(ev_te).reindex(columns=X.columns, fill_value=0)
        yt = incident_labels(ev_te).loc[Xt.index].to_numpy()
        proba = model.predict_proba(Xt)
        pred = proba.argmax(1)
        metrics["test"] = {
            "macro_f1": float(f1_score(yt, pred, average="macro")),
            "report": classification_report(yt, pred, target_names=config.GRADES, output_dict=True, zero_division=0),
            "n_incidents": int(len(Xt)),
        }
        sim = simulate(proba, yt)
        metrics["policy_simulation"] = sim.to_dict(orient="records")
        sim.to_csv(config.REPORTS_DIR / "policy_simulation.csv", index=False)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ConfusionMatrixDisplay.from_predictions(yt, pred, display_labels=config.GRADES, normalize="true",
                                                values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
        ax.set_title("Test confusion matrix (row-normalised)")
        fig.tight_layout()
        fig.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=120)
        plt.close(fig)
        tp = metrics["test"]["report"]["TruePositive"]
        log.info("TEST macro-F1=%.4f | TruePositive precision=%.3f recall=%.3f", metrics["test"]["macro_f1"],
                 tp["precision"], tp["recall"])
        log.info("policy simulation:\n%s", sim.to_string(index=False))

    imp = sorted(zip(X.columns, model.booster_.feature_importance("gain")), key=lambda t: -t[1])[:20]
    metrics["top_features_gain"] = [[f, round(float(g), 1)] for f, g in imp]
    metrics["train_seconds"] = round(time.time() - t0, 1)
    joblib.dump({"model": model, "featurizer": fz, "columns": list(X.columns), "version": "1.0.0"}, out_bundle)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("saved %s (%.1fs)", out_bundle, time.time() - t0)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(config.TRAIN_CSV))
    ap.add_argument("--test", default=str(config.TEST_CSV))
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--n-estimators", type=int, default=300)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.train, args.test or None, args.nrows, args.n_estimators)


if __name__ == "__main__":
    main()
