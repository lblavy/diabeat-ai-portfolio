from __future__ import annotations

import pandas as pd

from diabeat_ui.schemas import PatientInferenceInput

GENDER_MAP = {"male": 1, "female": 2}
FAMILY_HISTORY_MAP = {"yes": 1, "no": 0}
YES_NO_UNKNOWN_MAP = {"yes": 1, "no": 2}

BASIC_COLUMNS = [
    "age",
    "gender",
    "bmi",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "cholesterol",
    "family_history",
    "smoker",
    "physical_activity_level",
]

BIO_COLUMNS = BASIC_COLUMNS + ["glucose_level", "hba1c", "triglycerides"]


# Check whether the complete biomarker triplet is available.
def has_biomarkers(payload: PatientInferenceInput) -> bool:
    return all(
        value is not None
        for value in (payload.glucose_level, payload.hba1c, payload.triglycerides)
    )


# Convert the API payload into the model-ready encoded row.
def to_model_row(payload: PatientInferenceInput) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "age": payload.age,
        "gender": GENDER_MAP[payload.gender],
        "bmi": payload.bmi,
        "blood_pressure_systolic": payload.blood_pressure_systolic,
        "blood_pressure_diastolic": payload.blood_pressure_diastolic,
        "cholesterol": payload.cholesterol,
        "family_history": FAMILY_HISTORY_MAP[payload.family_history],
        "smoker": YES_NO_UNKNOWN_MAP[payload.smoker],
        "physical_activity_level": YES_NO_UNKNOWN_MAP[payload.physical_activity_level],
    }

    if has_biomarkers(payload):
        row["glucose_level"] = float(payload.glucose_level)
        row["hba1c"] = float(payload.hba1c)
        row["triglycerides"] = float(payload.triglycerides)

    return row


# Build the one-row dataframe expected by the basic model.
def to_basic_dataframe(payload: PatientInferenceInput) -> pd.DataFrame:
    row = to_model_row(payload)
    return pd.DataFrame([{column: row[column] for column in BASIC_COLUMNS}])


# Build the one-row dataframe expected by the biomarker model.
def to_bio_dataframe(payload: PatientInferenceInput) -> pd.DataFrame:
    row = to_model_row(payload)
    return pd.DataFrame([{column: row[column] for column in BIO_COLUMNS}])
