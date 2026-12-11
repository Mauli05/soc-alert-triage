"""Evidence -> incident-level features, incl. out-of-fold target encoding of detectors.

Triage decisions are made per INCIDENT, so evidence rows are aggregated to one row per (OrgId, IncidentId).
High-cardinality IDs (DetectorId, AlertTitle) are turned into "historical grade rates" with smoothing and
computed OUT-OF-FOLD on training data to avoid target leakage.
"""
from __future__ import annotations

import logging

import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config

log = logging.getLogger(__name__)


def load_evidence(path, nrows: int | None = None) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns
    if hasattr(path, "seek"):          # file-like objects (e.g. Streamlit uploads) must be rewound
        path.seek(0)
    cols = [c for c in config.USECOLS if c in head]
    df = pd.read_csv(path, usecols=cols, nrows=nrows, low_memory=False)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    if config.TARGET in df.columns:
        df = df.dropna(subset=[config.TARGET])
    log.info("loaded %s: %d evidence rows, %d incidents", getattr(path, "name", path), len(df),
             df.groupby(config.KEYS).ngroups)
    return df


def base_aggregates(ev: pd.DataFrame) -> pd.DataFrame:
    g = ev.groupby(config.KEYS)
    out = g.agg(
        n_evidence=("AlertId", "size"), n_alerts=("AlertId", "nunique"), n_detectors=("DetectorId", "nunique"),
        n_titles=("AlertTitle", "nunique"), n_categories=("Category", "nunique"),
        n_entity_types=("EntityType", "nunique"), n_devices=("DeviceId", "nunique"), n_ips=("IpAddress", "nunique"),
        n_accounts=("AccountSid", "nunique"), n_countries=("CountryCode", "nunique"), n_os=("OSFamily", "nunique"),
        t_min=("Timestamp", "min"), t_max=("Timestamp", "max"),
    )
    out["duration_min"] = (out.pop("t_max") - out["t_min"]).dt.total_seconds() / 60
    out["start_hour"] = out["t_min"].dt.hour
    out["start_weekday"] = out.pop("t_min").dt.weekday
    out["night"] = ((out["start_hour"] < 6) | (out["start_hour"] >= 22)).astype(int)
    out["evidence_per_alert"] = out["n_evidence"] / out["n_alerts"]
    flags = ev.assign(
        impacted=(ev["EvidenceRole"] == "Impacted"),
        verdict_malicious=(ev.get("LastVerdict") == "Malicious"),
        verdict_suspicious=(ev.get("LastVerdict") == "Suspicious"),
        verdict_clean=(ev.get("LastVerdict") == "NoThreatsFound"),
        suspicious_level=(ev.get("SuspicionLevel") == "Suspicious"),
    ).groupby(config.KEYS)[["impacted", "verdict_malicious", "verdict_suspicious", "verdict_clean", "suspicious_level"]]
    out = out.join(flags.mean().add_prefix("share_")).join(flags.sum().add_prefix("n_")[["n_verdict_malicious"]])
    ent = pd.crosstab([ev["OrgId"], ev["IncidentId"]], ev["EntityType"]).add_prefix("ent_")
    return out.join(ent).fillna(0)


class IncidentFeaturizer:
    """Fit on training evidence; transform any evidence table into a model-ready incident matrix."""

    def fit(self, ev: pd.DataFrame) -> "IncidentFeaturizer":
        self.categories_ = ev["Category"].value_counts().index[: config.TOP_CATEGORIES].tolist()
        techs = ev["MitreTechniques"].dropna().str.split(";").explode()
        self.techniques_ = techs.value_counts().index[: config.TOP_TECHNIQUES].tolist()
        self.entity_cols_ = sorted(f"ent_{e}" for e in ev["EntityType"].dropna().unique())
        self.prior_ = ev.drop_duplicates(config.KEYS)[config.TARGET].value_counts(normalize=True).reindex(config.GRADES).fillna(0)
        self.te_tables_ = {c: self._te_table(ev, c) for c in ("DetectorId", "AlertTitle")}
        return self

    def _te_table(self, ev: pd.DataFrame, col: str) -> pd.DataFrame:
        """Smoothed P(grade | detector) computed at alert level."""
        a = ev.drop_duplicates(["IncidentId", "AlertId"])
        counts = pd.crosstab(a[col], a[config.TARGET]).reindex(columns=config.GRADES, fill_value=0)
        n = counts.sum(axis=1)
        m = config.TE_SMOOTHING
        return (counts.add(self.prior_ * m, axis=1)).div(n + m, axis=0)

    def _te_features(self, ev: pd.DataFrame, tables: dict) -> pd.DataFrame:
        parts = []
        for col, tab in tables.items():
            enc = ev[config.KEYS + [col]].drop_duplicates().join(tab, on=col)
            enc[config.GRADES] = enc[config.GRADES].fillna(self.prior_)
            agg = enc.groupby(config.KEYS)[config.GRADES].agg(["mean", "max"])
            agg.columns = [f"te_{col}_{g}_{s}" for g, s in agg.columns]
            parts.append(agg)
        return pd.concat(parts, axis=1)

    def _multi_hot(self, ev: pd.DataFrame) -> pd.DataFrame:
        cat = pd.crosstab([ev["OrgId"], ev["IncidentId"]], ev["Category"]).reindex(columns=self.categories_, fill_value=0)
        cat = (cat > 0).astype(int).add_prefix("cat_")
        t = ev[config.KEYS + ["MitreTechniques"]].dropna()
        t = t.assign(tech=t["MitreTechniques"].str.split(";")).explode("tech").reset_index(drop=True)
        tech = pd.crosstab([t["OrgId"], t["IncidentId"]], t["tech"]).reindex(columns=self.techniques_, fill_value=0)
        tech = (tech > 0).astype(int).add_prefix("tech_")
        tech["n_techniques"] = t.groupby(config.KEYS)["tech"].nunique()
        return cat.join(tech, how="left")

    def transform(self, ev: pd.DataFrame, te: pd.DataFrame | None = None) -> pd.DataFrame:
        X = base_aggregates(ev)
        for c in self.entity_cols_:
            if c not in X.columns:
                X[c] = 0
        X = X[[c for c in X.columns if not c.startswith("ent_") or c in self.entity_cols_]]
        X = X.join(self._multi_hot(ev)).join(te if te is not None else self._te_features(ev, self.te_tables_))
        return X.fillna(0).sort_index()

    def fit_transform_oof(self, ev: pd.DataFrame, n_folds: int = config.N_FOLDS) -> pd.DataFrame:
        """Training matrix with OUT-OF-FOLD target encodings (folds grouped by organisation)."""
        self.fit(ev)
        inc = ev[config.KEYS].drop_duplicates().reset_index(drop=True)
        te_parts = []
        for tr, va in GroupKFold(n_splits=n_folds).split(inc, groups=inc["OrgId"]):
            tr_keys = inc.iloc[tr].set_index(config.KEYS).index
            va_keys = inc.iloc[va].set_index(config.KEYS).index
            idx = ev.set_index(config.KEYS).index
            ev_tr, ev_va = ev[idx.isin(tr_keys)], ev[idx.isin(va_keys)]
            tables = {c: self._te_table(ev_tr, c) for c in ("DetectorId", "AlertTitle")}
            te_parts.append(self._te_features(ev_va, tables))
        return self.transform(ev, te=pd.concat(te_parts))


def incident_labels(ev: pd.DataFrame) -> pd.Series:
    y = ev.groupby(config.KEYS)[config.TARGET].first().map({g: i for i, g in enumerate(config.GRADES)})
    return y.sort_index()
