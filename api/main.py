"""Triage API: POST evidence rows of one or more incidents, get grade probabilities + action + reasons.

Run: uvicorn api.main:app --port 8000
A SOAR playbook can call /triage when an incident is created and write the result back as incident tags.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.predict import TriageModel  # noqa: E402

app = FastAPI(title="SOC Incident Triage API", version="1.0.0")


@lru_cache(maxsize=1)
def model() -> TriageModel:
    if not config.BUNDLE_PATH.exists():
        raise HTTPException(503, "Model not trained. Run: python -m src.train")
    return TriageModel()


class Evidence(BaseModel):
    rows: list[dict] = Field(..., description="GUIDE-format evidence rows (OrgId, IncidentId, AlertId, Timestamp, ...)")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": config.BUNDLE_PATH.exists()}


@app.post("/triage")
def triage(body: Evidence):
    if not body.rows:
        raise HTTPException(400, "rows must not be empty")
    df = pd.DataFrame(body.rows)
    missing = {"OrgId", "IncidentId", "AlertId", "Timestamp", "DetectorId", "Category"} - set(df.columns)
    if missing:
        raise HTTPException(422, f"missing columns: {sorted(missing)}")
    return model().predict(df.drop(columns=[config.TARGET], errors="ignore")).to_dict(orient="records")
