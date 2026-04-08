from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = PROJECT_ROOT / "diabeat-ui"
STATIC_DIR = APP_ROOT / "static"
RESOURCES_DIR = APP_ROOT / "ressources"

WORK_DIR = PROJECT_ROOT / "work"
AUDIT_DIR = WORK_DIR / "diabeat_ui_audit"
PREDICT_AUDIT_LOG_PATH = AUDIT_DIR / "predict_requests.jsonl"

MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_TRACKING_URI = f"file:{MLRUNS_DIR.as_posix()}"

PROCESSED_BASIC_PATH = PROJECT_ROOT / "data" / "processed" / "nhanes_basic.parquet"
PROCESSED_BIO_PATH = PROJECT_ROOT / "data" / "processed" / "nhanes_bio.parquet"

BACKGROUND_SAMPLE_SIZE = 200
DEFAULT_EXPLANATION_COUNT = 3
DEMO_API_KEY = os.getenv("DIABEAT_DEMO_API_KEY", "diabeat-demo-token-2026")

DISCLAIMER_TEXT = (
    "Cette application fournit une aide à la décision. "
    "Elle ne remplace ni un diagnostic médical, ni une évaluation clinique complète."
)

MODEL_SPECS = {
    "basic": {
        "title": "Analyse du profil clinique de base",
        "experiment_name": "nhanes_basic_diabetes_risk",
        "run_name_prefix": "basic_final_",
        "background_path": PROCESSED_BASIC_PATH,
        "target_col": "diabetes_risk",
        "input_columns": [
            "age",
            "gender",
            "bmi",
            "blood_pressure_systolic",
            "blood_pressure_diastolic",
            "cholesterol",
            "family_history",
            "smoker",
            "physical_activity_level",
        ],
    },
    "bio": {
        "title": "Analyse des biomarqueurs",
        "experiment_name": "nhanes_bio_diabetes_diagnosed",
        "run_name_prefix": "bio_final_",
        "background_path": PROCESSED_BIO_PATH,
        "target_col": "diabetes_diagnosed",
        "input_columns": [
            "age",
            "gender",
            "bmi",
            "blood_pressure_systolic",
            "blood_pressure_diastolic",
            "cholesterol",
            "family_history",
            "smoker",
            "physical_activity_level",
            "glucose_level",
            "hba1c",
            "triglycerides",
        ],
    },
}
