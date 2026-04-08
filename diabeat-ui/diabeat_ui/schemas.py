from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PatientInferenceInput(BaseModel):
    age: int = Field(ge=18, le=120)
    gender: Literal["male", "female"]
    bmi: float = Field(gt=0, le=150)
    blood_pressure_systolic: float = Field(gt=0, le=350)
    blood_pressure_diastolic: float = Field(gt=0, le=250)
    cholesterol: float = Field(gt=0, le=1000)
    family_history: Literal["yes", "no"]
    smoker: Literal["yes", "no"]
    physical_activity_level: Literal["yes", "no"]
    glucose_level: float | None = Field(default=None, gt=0, le=1000)
    hba1c: float | None = Field(default=None, gt=0, le=30)
    triglycerides: float | None = Field(default=None, gt=0, le=5000)

    @model_validator(mode="after")
    def validate_biomarker_triplet(self) -> "PatientInferenceInput":
        biomarker_values = [self.glucose_level, self.hba1c, self.triglycerides]
        provided_count = sum(value is not None for value in biomarker_values)
        if provided_count not in {0, 3}:
            raise ValueError(
                "Les biomarqueurs doivent être tous absents ou tous renseignés ensemble."
            )
        return self


class ContributorItem(BaseModel):
    label: str
    effect: str
    detail: str


class ModelInterpretation(BaseModel):
    status: Literal["available", "not_run"]
    signal_level: Literal["attention", "no_strong_signal", "not_applicable"]
    title: str
    summary: str
    contributors: list[ContributorItem] = Field(default_factory=list)
    not_run_reason: str | None = None


class PredictionResponse(BaseModel):
    global_summary: str
    basic: ModelInterpretation
    bio: ModelInterpretation
    disclaimer: str
