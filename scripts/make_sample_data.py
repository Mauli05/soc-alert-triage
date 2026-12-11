"""Generate a synthetic dataset in the Microsoft GUIDE (Kaggle "Microsoft Security Incident Prediction") *format*.

Each row is one piece of EVIDENCE (an entity: IP, user, file, device, URL, mailbox...) attached to an ALERT,
which belongs to an INCIDENT (OrgId + IncidentId). The target is IncidentGrade:
TruePositive / BenignPositive / FalsePositive.

Hidden structure the model can learn (as in real SOC data):
  * detectors have very different historical false-positive rates
  * multi-alert, multi-entity incidents spanning several ATT&CK tactics are more often true positives
  * evidence with LastVerdict=Malicious pushes towards TruePositive
  * some organisations close far more incidents as BenignPositive (analyst habits)

    python scripts/make_sample_data.py --train-incidents 7000 --test-incidents 2500
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(21)
GRADES = np.array(["TruePositive", "BenignPositive", "FalsePositive"])
CATEGORIES = ["InitialAccess", "Execution", "Persistence", "PrivilegeEscalation", "DefenseEvasion", "CredentialAccess",
              "Discovery", "LateralMovement", "Collection", "Exfiltration", "CommandAndControl", "Impact",
              "SuspiciousActivity", "Malware", "Ransomware"]
CAT_TP_BIAS = {"CredentialAccess": 0.8, "LateralMovement": 1.0, "Exfiltration": 1.0, "Ransomware": 1.6, "Impact": 1.0,
               "CommandAndControl": 0.7, "Malware": 0.5, "InitialAccess": 0.0, "SuspiciousActivity": -0.9,
               "Discovery": -0.4, "Execution": 0.1, "Persistence": 0.2, "DefenseEvasion": 0.3,
               "PrivilegeEscalation": 0.5, "Collection": 0.3}
TECHNIQUES = ["T1566", "T1566.002", "T1078", "T1078.004", "T1059.001", "T1059.003", "T1110", "T1110.003", "T1003",
              "T1003.001", "T1021.001", "T1021.002", "T1047", "T1053.005", "T1105", "T1071.001", "T1486", "T1490",
              "T1548.002", "T1562.001", "T1070.001", "T1082", "T1087", "T1114", "T1567.002", "T1098", "T1136",
              "T1204.002", "T1027", "T1055"]
ENTITY_TYPES = ["User", "Ip", "Machine", "File", "Process", "Url", "MailMessage", "Mailbox", "CloudApplication",
                "RegistryValue", "CloudLogonSession", "MailCluster"]
OS = ["Windows", "Linux", "macOS", "Android", "iOS", "Other"]
COUNTRIES = list(range(1, 60))


def make_detectors(n=320):
    cat = RNG.choice(CATEGORIES, n)
    bias = np.array([CAT_TP_BIAS[c] for c in cat])
    # each detector has its own mix of outcomes (TP, BP, FP): some are noisy, some are precise
    alpha = np.c_[np.exp(bias) * 1.2, np.full(n, 1.5), np.full(n, 0.9)]
    profile = np.vstack([RNG.dirichlet(a * 0.8) for a in alpha])
    techs = [";".join(RNG.choice(TECHNIQUES, RNG.integers(0, 3), replace=False)) for _ in range(n)]
    pop = 1 / (np.arange(1, n + 1) ** 0.6)                      # popular detectors fire much more often
    return pd.DataFrame({"DetectorId": np.arange(n), "AlertTitle": RNG.permutation(np.arange(n) * 7 + 3),
                         "Category": cat, "p_tp": profile[:, 0], "p_bp": profile[:, 1], "p_fp": profile[:, 2],
                         "pop": pop / pop.sum(), "MitreTechniques": techs})


# Generative story per grade (latent class model): grade -> how the incident looks
STORY = {   # alerts geometric p, P(night), P(malicious verdict), P(clean verdict), entity variety
    "TruePositive": dict(geo=0.38, night=0.32, mal=0.55, clean=0.10, ents=(2, 5)),
    "BenignPositive": dict(geo=0.62, night=0.10, mal=0.08, clean=0.40, ents=(1, 4)),
    "FalsePositive": dict(geo=0.78, night=0.14, mal=0.03, clean=0.55, ents=(1, 3)),
}
GRADE_PRIOR = np.array([0.36, 0.43, 0.21])                      # TP, BP, FP (close to the real GUIDE split)


def incidents(n, n_orgs, detectors, org_bp, start_id, t0):
    rows, alert_id = [], start_id * 10
    pcol = {"TruePositive": "p_tp", "BenignPositive": "p_bp", "FalsePositive": "p_fp"}
    for inc in range(start_id, start_id + n):
        org = int(RNG.integers(0, n_orgs))
        prior = GRADE_PRIOR * np.array([1.0, np.exp(org_bp[org]), 1.0])   # some orgs close more as BenignPositive
        grade = RNG.choice(GRADES, p=prior / prior.sum())
        st = STORY[grade]
        n_alerts = int(min(RNG.geometric(st["geo"]), 15))
        w = detectors["pop"] * detectors[pcol[grade]]
        dets = detectors.iloc[RNG.choice(len(detectors), n_alerts, p=w / w.sum())]
        t_start = t0 + pd.Timedelta(minutes=int(RNG.integers(0, 60 * 24 * 60)))
        if RNG.random() < st["night"]:
            t_start = t_start.normalize() + pd.Timedelta(hours=int(RNG.choice([22, 23, 0, 1, 2, 3, 4, 5])),
                                                         minutes=int(RNG.integers(0, 60)))
        malicious_verdict = RNG.random() < st["mal"]
        for _, d in dets.iterrows():
            alert_id += 1
            t = t_start + pd.Timedelta(minutes=int(RNG.integers(0, 240)))
            for _ in range(int(RNG.integers(*st["ents"]))):
                et = RNG.choice(ENTITY_TYPES)
                verdict = np.nan
                if et in ("File", "Process", "Url", "MailMessage"):
                    if malicious_verdict and RNG.random() < 0.7:
                        verdict = "Malicious"
                    elif RNG.random() < st["clean"]:
                        verdict = "NoThreatsFound"
                    elif RNG.random() < 0.3:
                        verdict = "Suspicious"
                rows.append({
                    "OrgId": org, "IncidentId": inc, "AlertId": alert_id,
                    "Timestamp": t.strftime("%Y-%m-%dT%H:%M:%S.000Z"), "DetectorId": int(d.DetectorId),
                    "AlertTitle": int(d.AlertTitle), "Category": d.Category,
                    "MitreTechniques": d.MitreTechniques if d.MitreTechniques else np.nan,
                    "IncidentGrade": grade, "EntityType": et,
                    "EvidenceRole": RNG.choice(["Impacted", "Related"], p=[0.45, 0.55]),
                    "DeviceId": int(RNG.integers(0, 5000)), "IpAddress": int(RNG.integers(0, 20000)),
                    "AccountSid": int(RNG.integers(0, 8000)), "OSFamily": int(RNG.integers(0, len(OS))),
                    "SuspicionLevel": RNG.choice(["Suspicious", np.nan], p=[0.25, 0.75]) if et in ("File", "Process") else np.nan,
                    "LastVerdict": verdict, "CountryCode": int(RNG.choice(COUNTRIES)), "ThreatFamily": np.nan,
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-incidents", type=int, default=6000)
    ap.add_argument("--test-incidents", type=int, default=2500)
    ap.add_argument("--orgs", type=int, default=40)
    ap.add_argument("--out", default="data/sample")
    args = ap.parse_args()
    dets = make_detectors()
    org_bp = RNG.normal(0.0, 0.5, args.orgs)
    t0 = pd.Timestamp("2024-06-01")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, start in (("GUIDE_Train.csv", args.train_incidents, 0),
                           ("GUIDE_Test.csv", args.test_incidents, 1_000_000)):
        df = pd.DataFrame(incidents(n, args.orgs, dets, org_bp, start, t0))
        df.insert(0, "Id", np.arange(len(df)) + start * 10)
        df.to_csv(out / name, index=False)
        g = df.drop_duplicates("IncidentId")["IncidentGrade"].value_counts(normalize=True).round(3).to_dict()
        print(f"{name}: {len(df)} evidence rows, {df.IncidentId.nunique()} incidents, grades {g}")


if __name__ == "__main__":
    main()
