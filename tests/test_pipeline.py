from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import config
from src.features import IncidentFeaturizer, base_aggregates, incident_labels, load_evidence
from src.policy import decide, simulate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ev():
    return load_evidence(config.TRAIN_CSV, nrows=3000)


def test_aggregation_one_row_per_incident(ev):
    agg = base_aggregates(ev)
    assert len(agg) == ev.groupby(config.KEYS).ngroups
    assert (agg["n_alerts"] >= 1).all() and (agg["n_evidence"] >= agg["n_alerts"]).all()


def test_oof_target_encoding_no_leakage(ev):
    fz = IncidentFeaturizer()
    X_oof = fz.fit_transform_oof(ev)
    X_in = fz.transform(ev)                     # in-sample encodings (leaky) for comparison
    y = incident_labels(ev).loc[X_oof.index]
    col = "te_DetectorId_TruePositive_mean"
    corr_oof = np.corrcoef(X_oof[col], y == 2)[0, 1]
    corr_in = np.corrcoef(X_in[col], y == 2)[0, 1]
    assert corr_in >= corr_oof                  # in-sample encoding is optimistic -> OOF is required
    assert list(X_oof.columns) == list(X_in.columns)


def test_policy():
    p = np.array([[0.95, 0.04, 0.01], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3]])
    assert list(decide(p)) == ["suggest closure (1-click confirm)", "escalate (top of queue)", "normal queue"]
    sim = simulate(p, np.array([0, 2, 1]), thresholds=(0.9,))
    assert sim.loc[0, "true_positives_wrongly_closed"] == 0


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from src.train import run
    return run(n_estimators=200, out_bundle=tmp_path_factory.mktemp("m") / "b.joblib")


def test_training(trained):
    assert trained["test"]["macro_f1"] > 0.65
    assert trained["test"]["report"]["TruePositive"]["recall"] > 0.7


def test_api_and_app():
    if not config.BUNDLE_PATH.exists():
        from src.train import run
        run(n_estimators=200)
    from api.main import app
    c = TestClient(app)
    rows = pd.read_csv(config.TEST_CSV, nrows=40).drop(columns=[config.TARGET])
    r = c.post("/triage", json={"rows": rows.astype(object).where(rows.notna(), None).to_dict(orient="records")})
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out) == rows.groupby(config.KEYS).ngroups and "action" in out[0]
    assert c.post("/triage", json={"rows": [{"x": 1}]}).status_code == 422
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=240)
    at.run()
    assert not at.exception
