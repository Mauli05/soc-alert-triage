"""SOC triage queue powered by the incident-grade model.   Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.features import incident_labels, load_evidence  # noqa: E402
from src.policy import simulate  # noqa: E402
from src.predict import TriageModel  # noqa: E402

st.set_page_config(page_title="SOC Alert Triage", page_icon="🚨", layout="wide")


@st.cache_resource(show_spinner="Loading model…")
def get_model() -> TriageModel:
    if not config.BUNDLE_PATH.exists():
        from src.train import run
        run()
    return TriageModel()


@st.cache_data(show_spinner="Scoring incidents…")
def score(path_or_bytes, name: str):
    ev = load_evidence(path_or_bytes)
    labels = incident_labels(ev) if config.TARGET in ev.columns else None
    q = get_model().predict(ev.drop(columns=[config.TARGET], errors="ignore"))
    return q, labels


model = get_model()
st.title("🚨 SOC Alert Triage — True vs Benign vs False Positive")
st.caption("LightGBM on incident-level features (GUIDE format) · decision support only: analysts make the final call")

up = st.file_uploader("Evidence CSV in GUIDE format (default: bundled test set)", type=["csv"])
q, labels = score(up if up is not None else str(config.TEST_CSV), up.name if up else "sample")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Incidents", f"{len(q):,}")
c2.metric("Escalate", int((q["action"].str.startswith("escalate")).sum()))
c3.metric("Suggest closure", int((q["action"].str.startswith("suggest")).sum()))
c4.metric("Normal queue", int((q["action"] == "normal queue").sum()))

tab_q, tab_sim, tab_perf = st.tabs(["Prioritised queue", "Policy simulator", "Model performance"])
with tab_q:
    flt = st.multiselect("Show actions", sorted(q["action"].unique()), default=sorted(q["action"].unique()))
    view = q[q["action"].isin(flt)]
    st.dataframe(view.head(500), hide_index=True, column_config={
        "priority_score": st.column_config.ProgressColumn("priority (P(TP)×100)", min_value=0, max_value=100)})
    st.download_button("Download queue", view.to_csv(index=False), "triage_queue.csv")

with tab_sim:
    if labels is None:
        st.info("Upload labelled data (with IncidentGrade) to simulate the policy.")
    else:
        y = labels.reindex(pd.MultiIndex.from_frame(q[config.KEYS])).to_numpy()
        proba = q[[f"p_{g}" for g in config.GRADES]].to_numpy()
        minutes = st.slider("Analyst minutes per incident", 5, 60, 15)
        t = st.slider("Suggest closure when P(FalsePositive) ≥", 0.50, 0.99, config.AUTO_CLOSE_FP_PROB, 0.01)
        sim = simulate(proba, y, thresholds=(t,), minutes_per_incident=minutes).iloc[0]
        a, b, c = st.columns(3)
        a.metric("Queue suggested for closure", f"{sim.share_suggested_for_closure:.1%}")
        b.metric("Analyst hours saved", f"{sim.analyst_hours_saved:,.1f}")
        c.metric("True positives wrongly suggested", int(sim.true_positives_wrongly_closed),
                 delta=f"{sim.tp_miss_rate:.2%} of TPs", delta_color="inverse")
        curve = simulate(proba, y, thresholds=tuple(np.round(np.arange(0.5, 1.0, 0.02), 2)), minutes_per_incident=minutes)
        st.line_chart(curve.set_index("fp_threshold")[["share_suggested_for_closure", "tp_miss_rate"]])

with tab_perf:
    mp = config.REPORTS_DIR / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        a, b = st.columns(2)
        a.metric("Test macro-F1", f"{m['test']['macro_f1']:.3f}")
        b.metric("CV macro-F1 (unseen orgs)", f"{m['cv_macro_f1_mean']:.3f} ± {m['cv_macro_f1_std']:.3f}")
        st.dataframe(pd.DataFrame(m["test"]["report"]).T.style.format("{:.3f}"))
        st.bar_chart(pd.DataFrame(m["top_features_gain"], columns=["feature", "gain"]).set_index("feature"))
        if (config.REPORTS_DIR / "confusion_matrix.png").exists():
            st.image(str(config.REPORTS_DIR / "confusion_matrix.png"))
