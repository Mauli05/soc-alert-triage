from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "sample" / "GUIDE_Train.csv"
TEST_CSV = ROOT / "data" / "sample" / "GUIDE_Test.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BUNDLE_PATH = MODELS_DIR / "triage_bundle.joblib"
RANDOM_STATE = 42

GRADES = ["FalsePositive", "BenignPositive", "TruePositive"]      # class index 0, 1, 2
TARGET = "IncidentGrade"
KEYS = ["OrgId", "IncidentId"]

# Columns read from the (very wide) GUIDE files - everything else is ignored to save memory.
USECOLS = ["OrgId", "IncidentId", "AlertId", "Timestamp", "DetectorId", "AlertTitle", "Category", "MitreTechniques",
           "IncidentGrade", "EntityType", "EvidenceRole", "DeviceId", "IpAddress", "AccountSid", "OSFamily",
           "SuspicionLevel", "LastVerdict", "CountryCode"]

TOP_CATEGORIES = 15          # multi-hot alert categories
TOP_TECHNIQUES = 40          # multi-hot ATT&CK techniques
TE_SMOOTHING = 20            # target-encoding smoothing strength (pseudo-counts)
N_FOLDS = 5

# Triage policy
AUTO_CLOSE_FP_PROB = 0.90    # suggest closure only when the model is very sure it's a false positive
ESCALATE_TP_PROB = 0.70      # page on-call / top of queue
