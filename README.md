# ML Project 5 — SOC Alert Triage: True vs Benign vs False Positive

Reduces alert fatigue by predicting, for every incident, whether it is a **TruePositive**, **BenignPositive** or
**FalsePositive**, using the schema of Microsoft's **GUIDE** dataset (~1M real, analyst-graded incidents). Evidence rows
are aggregated to incident features, detectors are **target-encoded out-of-fold**, a **LightGBM** model predicts the
grade, and a **cost-aware policy** decides: escalate, normal queue, or suggest closure — with SHAP reason codes.

```mermaid
flowchart LR
    E[evidence rows: entities per alert] --> A[aggregate per incident]
    A --> T[OOF target encoding of DetectorId / AlertTitle]
    T --> M[LightGBM 3-class]
    M --> P[policy: escalate / normal / suggest closure]
    P --> Q[prioritised queue + reasons · API for SOAR]
```

## Project structure

```
ml5_soc_alert_triage/
├── data/sample/GUIDE_Train.csv, GUIDE_Test.csv   # GUIDE-format synthetic evidence (6,000 + 2,500 incidents)
├── notebooks/01_end_to_end_alert_triage.ipynb
├── src/
│   ├── features.py     # evidence loader, incident aggregation, multi-hot tactics/techniques, OOF target encoding
│   ├── policy.py       # actions from probabilities + business simulation (hours saved vs TPs wrongly closed)
│   ├── train.py        # GroupKFold(OrgId) CV, final model, test evaluation, reports
│   └── predict.py      # TriageModel: probabilities, action, priority score, SHAP reason codes
├── app/streamlit_app.py  # queue, policy simulator, performance
├── api/main.py           # POST /triage (for SOAR playbooks)
├── scripts/make_sample_data.py
└── tests/test_pipeline.py
```

## Quick start

```bash
cd ml5_soc_alert_triage
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train          # ~10 s
python -m src.predict        # writes reports/triage_queue.csv
streamlit run app/streamlit_app.py
uvicorn api.main:app --port 8000
pytest -q
```

## Real data: Microsoft GUIDE

Paper: *AI-Driven Guided Response for Security Operation Centers with Microsoft Copilot for Security* (arXiv 2407.09017).
Download `GUIDE_Train.csv` and `GUIDE_Test.csv` from Kaggle (“Microsoft Security Incident Prediction”) into `data/raw/`:

```bash
python -m src.train --train data/raw/GUIDE_Train.csv --test data/raw/GUIDE_Test.csv --nrows 3000000   # start smaller
python -m src.train --train data/raw/GUIDE_Train.csv --test data/raw/GUIDE_Test.csv                   # full (~16 GB RAM)
```

Only the needed columns are read. The same code works on your own SIEM exports once mapped to the GUIDE columns
(OrgId, IncidentId, AlertId, Timestamp, DetectorId, AlertTitle, Category, MitreTechniques, EntityType, …).

## Results on the bundled sample (synthetic — pipeline check)

| Metric | Value |
|---|---|
| Test macro-F1 | 0.799 |
| CV macro-F1 on unseen organisations (GroupKFold) | 0.794 ± 0.012 |
| TruePositive precision / recall | 0.875 / 0.880 |

Policy simulation (test set, 15 min per incident):

| Suggest closure if P(FP) ≥ | Queue suggested | Actually FP | TPs wrongly suggested | Hours saved |
|---|---|---|---|---|
| 0.80 | 12.5% | 82% | 5 (0.6%) | 78 |
| 0.90 | 7.0% | 93% | 1 (0.1%) | 44 |
| 0.95 | 2.9% | 97% | 0 | 18 |

Lesson learned while building it: `class_weight="balanced"` and an over-complex model made P(FP) over-confident, so a
“90%” closure threshold was right only ~77% of the time. A simpler, unweighted model is much better calibrated — always
check calibration before turning probabilities into automatic actions.

## How it works

1. **Aggregation** — per incident: #evidence, #alerts, #detectors, #tactics, #entity types, devices, IPs, accounts,
   countries, duration, start hour, night flag, verdict shares (Malicious / Suspicious / NoThreatsFound), entity-type counts.
2. **Multi-hot** top categories and ATT&CK techniques.
3. **Target encoding** — smoothed P(grade | DetectorId) and P(grade | AlertTitle), computed **out-of-fold** with folds
   grouped by organisation (in-sample encoding leaks the label — there's a test that proves it).
4. **Validation** — GroupKFold by `OrgId`, so the model is tested on tenants it has never seen.
5. **Policy** — P(TP) ≥ 0.7 → escalate; P(FP) ≥ 0.9 → suggest closure (one-click analyst confirmation); never
   auto-close critical-severity incidents in production.

## Resume bullet

> Built an incident-triage model on Microsoft's GUIDE schema (LightGBM, out-of-fold detector encoding, org-grouped
> validation) reaching [X] macro-F1; designed a calibrated triage policy that de-prioritises [Y]% of the queue while
> wrongly suggesting closure for < [Z]% of true positives.
