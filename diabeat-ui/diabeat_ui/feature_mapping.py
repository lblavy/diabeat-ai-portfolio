from __future__ import annotations

from collections import defaultdict

FEATURE_GROUPS = {
    "age": ("age", "Âge"),
    "bmi": ("bmi", "IMC"),
    "blood_pressure_systolic": ("blood_pressure_systolic", "Pression systolique"),
    "blood_pressure_diastolic": ("blood_pressure_diastolic", "Pression diastolique"),
    "cholesterol": ("cholesterol", "Cholestérol"),
    "glucose_level": ("glucose_level", "Glucose"),
    "hba1c": ("hba1c", "HbA1c"),
    "triglycerides": ("triglycerides", "Triglycérides"),
    "is_male": ("gender", "Sexe"),
    "family_history_yes": ("family_history", "Antécédents familiaux"),
    "family_history_no": ("family_history", "Antécédents familiaux"),
    "smoker_yes": ("smoker", "Tabac"),
    "smoker_no": ("smoker", "Tabac"),
    "physical_activity_level_yes": ("physical_activity_level", "Activité physique"),
    "physical_activity_level_no": ("physical_activity_level", "Activité physique"),
}


# Strip the transformer prefix from a generated feature name.
def normalize_feature_name(feature_name: str) -> str:
    if "__" in feature_name:
        return feature_name.split("__", 1)[1]
    return feature_name


# Aggregate encoded feature contributions under a clinical concept.
def group_contributions(feature_names: list[str], shap_values: list[float]) -> dict[str, float]:
    grouped: dict[str, float] = defaultdict(float)
    for feature_name, contribution in zip(feature_names, shap_values, strict=True):
        normalized_name = normalize_feature_name(feature_name)
        group_key, _ = FEATURE_GROUPS.get(
            normalized_name,
            (normalized_name, normalized_name.replace("_", " ").capitalize()),
        )
        grouped[group_key] += float(contribution)
    return dict(grouped)


# Return the UI label associated with one grouped feature key.
def get_feature_label(feature_key: str) -> str:
    for _, (group_key, label) in FEATURE_GROUPS.items():
        if group_key == feature_key:
            return label
    return feature_key.replace("_", " ").capitalize()


# Describe the submitted value associated with one grouped feature key.
def describe_feature_value(feature_key: str, payload: dict[str, object]) -> str:
    value = payload.get(feature_key)
    if feature_key == "age":
        return f"âge saisi : {value} ans"
    if feature_key == "bmi":
        return f"IMC saisi : {value}"
    if feature_key == "blood_pressure_systolic":
        return f"pression systolique saisie : {value} mmHg"
    if feature_key == "blood_pressure_diastolic":
        return f"pression diastolique saisie : {value} mmHg"
    if feature_key == "cholesterol":
        return f"cholestérol saisi : {value}"
    if feature_key == "glucose_level":
        return f"glucose saisi : {value}"
    if feature_key == "hba1c":
        return f"HbA1c saisie : {value}"
    if feature_key == "triglycerides":
        return f"triglycérides saisis : {value}"
    if feature_key == "gender":
        return "profil saisi : homme" if value == "male" else "profil saisi : femme"
    if feature_key == "family_history":
        return "antécédents familiaux : oui" if value == "yes" else "antécédents familiaux : non"
    if feature_key == "smoker":
        return "tabac : oui" if value == "yes" else "tabac : non"
    if feature_key == "physical_activity_level":
        return "activité physique déclarée : oui" if value == "yes" else "activité physique déclarée : non"
    return f"valeur saisie : {value}"
