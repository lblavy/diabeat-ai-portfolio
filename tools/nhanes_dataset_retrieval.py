from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------
# Config
# ---------------------------------------------------

# All currently usable public cycles for this schema.
CYCLES = [
    "1999-2000",
    "2001-2002",
    "2003-2004",
    "2005-2006",
    "2007-2008",
    "2009-2010",
    "2011-2012",
    "2013-2014",
    "2015-2016",
    "2017-2018",
    "2019-2020",
    "2021-2023",
]

# Output layout
OUTPUT_ROOT_DIR = "data/nhanes"
BY_CYCLE_DIR = f"{OUTPUT_ROOT_DIR}/by_cycle"
SUMMARY_FILE = f"{OUTPUT_ROOT_DIR}/cycle_summary.csv"
MISSINGNESS_FILE = f"{OUTPUT_ROOT_DIR}/cycle_missingness.csv"
PROVENANCE_FILE = f"{OUTPUT_ROOT_DIR}/column_provenance.csv"
LABEL_TRACE_FILE = f"{OUTPUT_ROOT_DIR}/tracabilite_cibles_diabetes.csv"
LABEL_REPORT_FILE = f"{OUTPUT_ROOT_DIR}/rapport_cibles_diabetes.csv"

# Optional full concat
WRITE_CONCATENATED = True
CONCAT_OUTPUT_CSV = f"{OUTPUT_ROOT_DIR}/all_cycles.csv"
CONCAT_INCLUDE_CYCLE_COLUMN = True

# Download cache
CACHE_DIR = "data/raw/nhanes_cache"

BASE_URL = "https://wwwn.cdc.gov/NCHS/Data/Nhanes/Public/{year}/DataFiles/{filename}"

MODULES = (
    "DEMO",
    "BMX",
    "BPX",
    "GLU",
    "GHB",
    "TCHOL",
    "TRIGLY",
    "SMQ",
    "PAQ",
    "DIQ",
    "MCQ",
    "OPXRET",
)

# Stable mapping of requested cycles to actual NHANES files.
CYCLE_FILES = {
    "1999-2000": {
        "year": "1999",
        "files": {
            "DEMO": "DEMO.xpt",
            "BMX": "BMX.xpt",
            "BPX": "BPX.xpt",
            "SMQ": "SMQ.xpt",
            "PAQ": "PAQ.xpt",
            "DIQ": "DIQ.xpt",
            "MCQ": "MCQ.xpt",
        },
    },
    "2001-2002": {
        "year": "2001",
        "files": {
            "DEMO": "DEMO_B.xpt",
            "BMX": "BMX_B.xpt",
            "BPX": "BPX_B.xpt",
            "SMQ": "SMQ_B.xpt",
            "PAQ": "PAQ_B.xpt",
            "DIQ": "DIQ_B.xpt",
            "MCQ": "MCQ_B.xpt",
        },
    },
    "2003-2004": {
        "year": "2003",
        "files": {
            "DEMO": "DEMO_C.xpt",
            "BMX": "BMX_C.xpt",
            "BPX": "BPX_C.xpt",
            "SMQ": "SMQ_C.xpt",
            "PAQ": "PAQ_C.xpt",
            "DIQ": "DIQ_C.xpt",
            "MCQ": "MCQ_C.xpt",
        },
    },
    "2005-2006": {
        "year": "2005",
        "files": {
            "DEMO": "DEMO_D.xpt",
            "BMX": "BMX_D.xpt",
            "BPX": "BPX_D.xpt",
            "GLU": "GLU_D.xpt",
            "GHB": "GHB_D.xpt",
            "TCHOL": "TCHOL_D.xpt",
            "TRIGLY": "TRIGLY_D.xpt",
            "SMQ": "SMQ_D.xpt",
            "PAQ": "PAQ_D.xpt",
            "DIQ": "DIQ_D.xpt",
            "MCQ": "MCQ_D.xpt",
            "OPXRET": "OPXRET_D.xpt",
        },
    },
    "2007-2008": {
        "year": "2007",
        "files": {
            "DEMO": "DEMO_E.xpt",
            "BMX": "BMX_E.xpt",
            "BPX": "BPX_E.xpt",
            "GLU": "GLU_E.xpt",
            "GHB": "GHB_E.xpt",
            "TCHOL": "TCHOL_E.xpt",
            "TRIGLY": "TRIGLY_E.xpt",
            "SMQ": "SMQ_E.xpt",
            "PAQ": "PAQ_E.xpt",
            "DIQ": "DIQ_E.xpt",
            "MCQ": "MCQ_E.xpt",
            "OPXRET": "OPXRET_E.xpt",
        },
    },
    "2009-2010": {
        "year": "2009",
        "files": {
            "DEMO": "DEMO_F.xpt",
            "BMX": "BMX_F.xpt",
            "BPX": "BPX_F.xpt",
            "GLU": "GLU_F.xpt",
            "GHB": "GHB_F.xpt",
            "TCHOL": "TCHOL_F.xpt",
            "TRIGLY": "TRIGLY_F.xpt",
            "SMQ": "SMQ_F.xpt",
            "PAQ": "PAQ_F.xpt",
            "DIQ": "DIQ_F.xpt",
            "MCQ": "MCQ_F.xpt",
        },
    },
    "2011-2012": {
        "year": "2011",
        "files": {
            "DEMO": "DEMO_G.xpt",
            "BMX": "BMX_G.xpt",
            "BPX": "BPX_G.xpt",
            "GLU": "GLU_G.xpt",
            "GHB": "GHB_G.xpt",
            "TCHOL": "TCHOL_G.xpt",
            "TRIGLY": "TRIGLY_G.xpt",
            "SMQ": "SMQ_G.xpt",
            "PAQ": "PAQ_G.xpt",
            "DIQ": "DIQ_G.xpt",
            "MCQ": "MCQ_G.xpt",
        },
    },
    "2013-2014": {
        "year": "2013",
        "files": {
            "DEMO": "DEMO_H.xpt",
            "BMX": "BMX_H.xpt",
            "BPX": "BPX_H.xpt",
            "GLU": "GLU_H.xpt",
            "GHB": "GHB_H.xpt",
            "TCHOL": "TCHOL_H.xpt",
            "TRIGLY": "TRIGLY_H.xpt",
            "SMQ": "SMQ_H.xpt",
            "PAQ": "PAQ_H.xpt",
            "DIQ": "DIQ_H.xpt",
            "MCQ": "MCQ_H.xpt",
        },
    },
    "2015-2016": {
        "year": "2015",
        "files": {
            "DEMO": "DEMO_I.xpt",
            "BMX": "BMX_I.xpt",
            "BPX": "BPX_I.xpt",
            "GLU": "GLU_I.xpt",
            "GHB": "GHB_I.xpt",
            "TCHOL": "TCHOL_I.xpt",
            "TRIGLY": "TRIGLY_I.xpt",
            "SMQ": "SMQ_I.xpt",
            "PAQ": "PAQ_I.xpt",
            "DIQ": "DIQ_I.xpt",
            "MCQ": "MCQ_I.xpt",
        },
    },
    "2017-2018": {
        "year": "2017",
        "files": {
            "DEMO": "DEMO_J.xpt",
            "BMX": "BMX_J.xpt",
            "BPX": "BPX_J.xpt",
            "GLU": "GLU_J.xpt",
            "GHB": "GHB_J.xpt",
            "TCHOL": "TCHOL_J.xpt",
            "TRIGLY": "TRIGLY_J.xpt",
            "SMQ": "SMQ_J.xpt",
            "PAQ": "PAQ_J.xpt",
            "DIQ": "DIQ_J.xpt",
            "MCQ": "MCQ_J.xpt",
        },
    },
    # Public "2019-2020" is represented by pre-pandemic files with "P_" prefix.
    "2019-2020": {
        "year": "2017",
        "files": {
            "DEMO": "P_DEMO.xpt",
            "BMX": "P_BMX.xpt",
            "BPX": "P_BPXO.xpt",
            "GLU": "P_GLU.xpt",
            "GHB": "P_GHB.xpt",
            "TCHOL": "P_TCHOL.xpt",
            "TRIGLY": "P_TRIGLY.xpt",
            "SMQ": "P_SMQ.xpt",
            "PAQ": "P_PAQ.xpt",
            "DIQ": "P_DIQ.xpt",
            "MCQ": "P_MCQ.xpt",
        },
    },
    "2021-2023": {
        "year": "2021",
        "files": {
            "DEMO": "DEMO_L.xpt",
            "BMX": "BMX_L.xpt",
            "BPX": "BPXO_L.xpt",
            "GLU": "GLU_L.xpt",
            "GHB": "GHB_L.xpt",
            "TCHOL": "TCHOL_L.xpt",
            "TRIGLY": "TRIGLY_L.xpt",
            "SMQ": "SMQ_L.xpt",
            "PAQ": "PAQ_L.xpt",
            "DIQ": "DIQ_L.xpt",
            "MCQ": "MCQ_L.xpt",
        },
    },
}

MODULE_COLUMNS = {
    "DEMO": ["SEQN", "RIDAGEYR", "RIAGENDR"],
    "BMX": ["SEQN", "BMXBMI"],
    "BPX": [
        "SEQN",
        "BPXSY1",
        "BPXSY2",
        "BPXSY3",
        "BPXSY4",
        "BPXDI1",
        "BPXDI2",
        "BPXDI3",
        "BPXDI4",
        "BPXOSY1",
        "BPXOSY2",
        "BPXOSY3",
        "BPXODI1",
        "BPXODI2",
        "BPXODI3",
    ],
    "GLU": ["SEQN", "LBXGLU"],
    "GHB": ["SEQN", "LBXGH"],
    "TCHOL": ["SEQN", "LBXTC"],
    "TRIGLY": ["SEQN", "LBXTR"],
    "SMQ": ["SEQN", "SMQ020"],
    "PAQ": ["SEQN", "PAQ605"],
    "DIQ": [
        "SEQN",
        "DIQ010",
        "DIQ050",
        "DIQ070",
        "DID040",
        "DIQ040G",
        "DID040G",
        "DIQ160",
        "DIQ170",
        "DIQ175A",
        "DIQ175B",
        "DIQ080",
    ],
    "MCQ": ["SEQN", "MCQ300C"],
    "OPXRET": ["SEQN", "OPDURET"],
}

# Direct mappings from NHANES variables to output columns.
DIRECT_TARGET_COLUMNS = {
    "patient_id": ["SEQN"],
    "age": ["RIDAGEYR"],
    "gender": ["RIAGENDR"],
    "bmi": ["BMXBMI"],
    "glucose_level": ["LBXGLU"],
    "hba1c": ["LBXGH"],
    "blood_pressure_systolic": ["BPXSY1", "BPXOSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXOSY2", "BPXOSY3"],
    "blood_pressure_diastolic": ["BPXDI1", "BPXODI1", "BPXDI2", "BPXDI3", "BPXDI4", "BPXODI2", "BPXODI3"],
    "cholesterol_total": ["LBXTC"],
    "triglycerides": ["LBXTR"],
    "diabetes_diagnosed": ["DIQ010"],
    "smoker": ["SMQ020"],
    "physical_activity_level": ["PAQ605"],
}

OUTPUT_COLUMNS = [
    "patient_id",
    "age",
    "gender",
    "bmi",
    "glucose_level",
    "hba1c",
    "blood_pressure",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "cholesterol",
    "cholesterol_total",
    "triglycerides",
    "diabetes_diagnosed",
    "diabetes_risk",
    "diabetes_type",
    "diabetes_cause",
    "family_history",
    "retinopathy_score",
    "smoker",
    "physical_activity_level",
]


def _decode_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.decode("utf-8") if isinstance(c, bytes) else c for c in df.columns]
    return df


def _is_valid_xpt(content: bytes) -> bool:
    return content[:32].startswith(b"HEADER RECORD")


def _sanitize_cycle_name(cycle: str) -> str:
    return cycle.replace("/", "-").replace(" ", "_")


def _cycle_year_bounds(cycle: str) -> tuple[int | None, int | None]:
    parts = cycle.split("-")
    if len(parts) != 2:
        return None, None
    try:
        start = int(parts[0])
        end = int(parts[1])
        return start, end
    except ValueError:
        return None, None


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _recode_yes_no_to_binary(series: pd.Series) -> pd.Series:
    # NHANES convention: 1=yes, 2=no, 7/9=refused/don't know.
    s = _coerce_numeric(series)
    out = pd.Series(pd.NA, index=s.index, dtype="Int64")
    out.loc[s == 1] = 1
    out.loc[s == 2] = 0
    return out


def _recode_retinopathy_from_opduret(series: pd.Series) -> pd.Series:
    # OPDURET: 10=no retinopathy; other non-missing codes indicate retinopathy grade.
    s = _coerce_numeric(series)
    out = pd.Series(pd.NA, index=s.index, dtype="Int64")
    out.loc[s == 10] = 0
    out.loc[s.notna() & (s != 10)] = 1
    return out


def _combine_first_available(df: pd.DataFrame, source_names: list[str]) -> pd.Series:
    existing = [c for c in source_names if c in df.columns]
    if not existing:
        return pd.Series(pd.NA, index=df.index)
    series = df[existing[0]]
    for col in existing[1:]:
        series = series.combine_first(df[col])
    return series


def _derive_diabetes_type(raw: pd.DataFrame) -> pd.Series:
    diagnosed = _recode_yes_no_to_binary(raw["DIQ010"]) if "DIQ010" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    insulin = _recode_yes_no_to_binary(raw["DIQ050"]) if "DIQ050" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    oral = _recode_yes_no_to_binary(raw["DIQ070"]) if "DIQ070" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    age_diag = _coerce_numeric(_combine_first_available(raw, ["DID040", "DIQ040G", "DID040G"]))

    dtype = pd.Series("unknown", index=raw.index, dtype="string")
    dtype.loc[diagnosed == 0] = "none"

    diabetic = diagnosed == 1
    rule_type1 = diabetic & (insulin == 1) & (oral == 0) & age_diag.notna() & (age_diag <= 30)
    rule_type2_oral = diabetic & (oral == 1)
    rule_type2_non_insulin = diabetic & (insulin == 0) & (oral == 0) & age_diag.notna() & (age_diag >= 30)

    dtype.loc[rule_type1] = "type_1"
    dtype.loc[rule_type2_oral | rule_type2_non_insulin] = "type_2"

    return dtype


def _derive_diabetes_cause(raw: pd.DataFrame) -> pd.Series:
    diagnosed = _recode_yes_no_to_binary(raw["DIQ010"]) if "DIQ010" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    family_diq = _recode_yes_no_to_binary(raw["DIQ175A"]) if "DIQ175A" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    family_mcq = _recode_yes_no_to_binary(raw["MCQ300C"]) if "MCQ300C" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    family = family_mcq.combine_first(family_diq)
    overweight_risk = _recode_yes_no_to_binary(raw["DIQ175B"]) if "DIQ175B" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")

    cause = pd.Series("unknown", index=raw.index, dtype="string")
    diabetic = diagnosed == 1
    cause.loc[diabetic & (family == 1)] = "hereditary"
    cause.loc[diabetic & (family != 1) & (overweight_risk == 1)] = "lifestyle"

    return cause


def download_xpt(session: requests.Session, year: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / filename

    # If cached file is HTML or any invalid content, force re-download.
    if local_path.exists():
        cached = local_path.read_bytes()
        if _is_valid_xpt(cached):
            return local_path
        local_path.unlink(missing_ok=True)

    url = BASE_URL.format(year=year, filename=filename)
    response = session.get(url, timeout=45)
    response.raise_for_status()

    if not _is_valid_xpt(response.content):
        raise ValueError(f"Invalid XPT payload downloaded from {url}")

    local_path.write_bytes(response.content)
    return local_path


def load_cycle_data(session: requests.Session, cycle: str, cache_dir: Path) -> pd.DataFrame:
    if cycle not in CYCLE_FILES:
        raise ValueError(f"Cycle not configured: {cycle}")

    cycle_conf = CYCLE_FILES[cycle]
    year = cycle_conf["year"]
    files = cycle_conf["files"]

    frames = []
    for module in MODULES:
        filename = files.get(module)
        if not filename:
            continue
        try:
            local_file = download_xpt(session, year, filename, cache_dir)
            df = pd.read_sas(local_file, format="xport")
            df = _decode_columns(df)

            wanted = [c for c in MODULE_COLUMNS[module] if c in df.columns]
            if "SEQN" not in wanted:
                print(f"[WARN] {cycle} / {module}: no SEQN column, skipped")
                continue

            frames.append(df[wanted].copy())
        except Exception as exc:
            print(f"[WARN] Could not load {cycle} / {module} ({filename}): {exc}")

    if not frames:
        return pd.DataFrame()

    merged = frames[0]
    for df in frames[1:]:
        merged = merged.merge(df, on="SEQN", how="outer")

    return merged


def build_final_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    final = pd.DataFrame(index=raw.index)
    ok_cols: list[str] = []
    missing_cols: list[str] = []

    # 1) Direct mapped columns.
    for target_name, source_names in DIRECT_TARGET_COLUMNS.items():
        final[target_name] = _combine_first_available(raw, source_names)

    # 2) Compatibility aliases.
    final["blood_pressure"] = final["blood_pressure_systolic"]
    final["cholesterol"] = final["cholesterol_total"]

    # 3) Derived columns requested.
    # family_history: prefer MCQ300C (close relative had diabetes), fallback DIQ175A.
    fam_mcq = _recode_yes_no_to_binary(raw["MCQ300C"]) if "MCQ300C" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    fam_diq = _recode_yes_no_to_binary(raw["DIQ175A"]) if "DIQ175A" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    final["family_history"] = fam_mcq.combine_first(fam_diq)

    # retinopathy_score: prefer exam-derived OPDURET, fallback self-report DIQ080.
    ret_exam = _recode_retinopathy_from_opduret(raw["OPDURET"]) if "OPDURET" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    ret_self = _recode_yes_no_to_binary(raw["DIQ080"]) if "DIQ080" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    final["retinopathy_score"] = ret_exam.combine_first(ret_self)

    # diabetes_risk: prefer DIQ170 (told health risk for diabetes), fallback DIQ160 (prediabetes).
    risk_primary = _recode_yes_no_to_binary(raw["DIQ170"]) if "DIQ170" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    risk_proxy = _recode_yes_no_to_binary(raw["DIQ160"]) if "DIQ160" in raw.columns else pd.Series(pd.NA, index=raw.index, dtype="Int64")
    final["diabetes_risk"] = risk_primary.combine_first(risk_proxy)

    # diabetes_type / diabetes_cause are derived from NHANES target-side variables only.
    final["diabetes_type"] = _derive_diabetes_type(raw)
    final["diabetes_cause"] = _derive_diabetes_cause(raw)

    # 4) Ensure stable output order and missing columns.
    for col in OUTPUT_COLUMNS:
        if col not in final.columns:
            final[col] = pd.NA
    final = final[OUTPUT_COLUMNS]

    # 5) Track availability at dataset level.
    for col in OUTPUT_COLUMNS:
        if final[col].notna().any():
            ok_cols.append(col)
        else:
            missing_cols.append(col)

    if "patient_id" in final.columns:
        final = final.dropna(subset=["patient_id"]).copy()
        final["patient_id"] = final["patient_id"].astype("Int64")

    return final, ok_cols, missing_cols


def cycle_missingness_rows(cycle: str, df: pd.DataFrame) -> list[dict]:
    rows = len(df)
    out = []
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        out.append(
            {
                "cycle": cycle,
                "colonne": col,
                "nb_non_nuls": non_null,
                "nb_lignes": rows,
                "taux_completude": (non_null / rows) if rows else 0.0,
            }
        )
    return out


def write_provenance_file(path: str) -> None:
    rows = [
        {
            "colonne_sortie": "blood_pressure_systolic",
            "colonnes_sources": "BPXSY1|BPXOSY1|BPXSY2|BPXSY3|BPXSY4|BPXOSY2|BPXOSY3",
            "transformation": "premiere valeur non manquante conservee",
            "notes": "Fallback sur mesures repetees si la 1re mesure est manquante.",
        },
        {
            "colonne_sortie": "blood_pressure_diastolic",
            "colonnes_sources": "BPXDI1|BPXODI1|BPXDI2|BPXDI3|BPXDI4|BPXODI2|BPXODI3",
            "transformation": "premiere valeur non manquante conservee",
            "notes": "Fallback sur mesures repetees si la 1re mesure est manquante.",
        },
        {
            "colonne_sortie": "blood_pressure",
            "colonnes_sources": "blood_pressure_systolic",
            "transformation": "copie alias",
            "notes": "Compatibilite avec un schema historique a une seule colonne tension.",
        },
        {
            "colonne_sortie": "cholesterol_total",
            "colonnes_sources": "LBXTC",
            "transformation": "copie directe",
            "notes": "Cholesterol total de laboratoire.",
        },
        {
            "colonne_sortie": "cholesterol",
            "colonnes_sources": "cholesterol_total",
            "transformation": "copie alias",
            "notes": "Compatibilite avec une colonne historique.",
        },
        {
            "colonne_sortie": "family_history",
            "colonnes_sources": "MCQ300C|DIQ175A",
            "transformation": "recode 1->1, 2->0, sinon NA; priorite MCQ300C puis DIQ175A",
            "notes": "Antecedents familiaux de diabete; couverture partielle selon les cycles.",
        },
        {
            "colonne_sortie": "retinopathy_score",
            "colonnes_sources": "OPDURET|DIQ080",
            "transformation": "OPDURET: 10->0 sinon non manquant->1; sinon DIQ080 recode 1->1,2->0",
            "notes": "Score binaire harmonise entre cycles.",
        },
        {
            "colonne_sortie": "diabetes_risk",
            "colonnes_sources": "DIQ170|DIQ160",
            "transformation": "recode 1->1, 2->0, sinon NA; priorite DIQ170 puis DIQ160",
            "notes": "DIQ160 est un proxy lorsque DIQ170 est absent.",
        },
        {
            "colonne_sortie": "diabetes_type",
            "colonnes_sources": "DIQ010|DIQ050|DIQ070|DID040|DIQ040G|DID040G",
            "transformation": "regles de typage conservatrices (none/type_1/type_2/unknown)",
            "notes": "Derive de variables cibles NHANES, sans utiliser les features cliniques du modele.",
        },
        {
            "colonne_sortie": "diabetes_cause",
            "colonnes_sources": "DIQ010|MCQ300C|DIQ175A|DIQ175B",
            "transformation": "regles de cause (hereditary/lifestyle/unknown)",
            "notes": "Derive de variables questionnaire cibles, sans deduire depuis les features du modele.",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def write_label_trace_file(path: str) -> None:
    rows = [
        {
            "cible": "diabetes_type",
            "regle_id": "DT0",
            "description": "si DIQ010 != 1 => none",
            "variables_sources": "DIQ010",
            "niveau_confiance": "eleve",
        },
        {
            "cible": "diabetes_type",
            "regle_id": "DT1",
            "description": "si DIQ010=1 et DIQ050=1 et DIQ070=0 et age_diagnostic<=30 => type_1",
            "variables_sources": "DIQ010|DIQ050|DIQ070|DID040|DIQ040G|DID040G",
            "niveau_confiance": "moyen",
        },
        {
            "cible": "diabetes_type",
            "regle_id": "DT2",
            "description": "si DIQ010=1 et (DIQ070=1 ou (DIQ050=0 et DIQ070=0 et age_diagnostic>=30)) => type_2",
            "variables_sources": "DIQ010|DIQ050|DIQ070|DID040|DIQ040G|DID040G",
            "niveau_confiance": "moyen",
        },
        {
            "cible": "diabetes_type",
            "regle_id": "DTX",
            "description": "sinon => unknown",
            "variables_sources": "DIQ010|DIQ050|DIQ070|DID040|DIQ040G|DID040G",
            "niveau_confiance": "faible",
        },
        {
            "cible": "diabetes_cause",
            "regle_id": "DC1",
            "description": "si DIQ010=1 et (MCQ300C=1 ou DIQ175A=1) => hereditary",
            "variables_sources": "DIQ010|MCQ300C|DIQ175A",
            "niveau_confiance": "moyen",
        },
        {
            "cible": "diabetes_cause",
            "regle_id": "DC2",
            "description": "si DIQ010=1 et DIQ175B=1 et pas hereditary => lifestyle",
            "variables_sources": "DIQ010|DIQ175B|MCQ300C|DIQ175A",
            "niveau_confiance": "faible",
        },
        {
            "cible": "diabetes_cause",
            "regle_id": "DCX",
            "description": "sinon => unknown",
            "variables_sources": "DIQ010|MCQ300C|DIQ175A|DIQ175B",
            "niveau_confiance": "faible",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def label_report_rows(cycle: str, df: pd.DataFrame) -> list[dict]:
    rows = []
    for cible in ["diabetes_type", "diabetes_cause"]:
        vc = df[cible].value_counts(dropna=False)
        for valeur, count in vc.items():
            rows.append(
                {
                    "cycle": cycle,
                    "cible": cible,
                    "valeur": "NA" if pd.isna(valeur) else str(valeur),
                    "nb_lignes": int(count),
                    "ratio": float(count) / len(df) if len(df) else 0.0,
                }
            )
    return rows


def main() -> None:
    output_root = Path(OUTPUT_ROOT_DIR)
    by_cycle_dir = Path(BY_CYCLE_DIR)
    cache_path = Path(CACHE_DIR)

    output_root.mkdir(parents=True, exist_ok=True)
    by_cycle_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    concat_frames = []
    summary_rows = []
    missingness_rows = []
    labels_rows = []

    for cycle in CYCLES:
        print(f"[INFO] Loading cycle: {cycle}")
        raw_cycle = load_cycle_data(session, cycle, cache_path)

        if raw_cycle.empty:
            print(f"[WARN] Aucune donnee chargee pour le cycle: {cycle}")
            summary_rows.append(
                {
                    "cycle": cycle,
                    "statut": "aucune_donnee",
                    "nb_lignes": 0,
                    "nb_colonnes": 0,
                    "nb_colonnes_manquantes": len(OUTPUT_COLUMNS),
                    "colonnes_manquantes": ",".join(OUTPUT_COLUMNS),
                    "fichier_sortie": "",
                }
            )
            continue

        final_cycle, ok_cols, missing_cols = build_final_dataset(raw_cycle)
        start_year, end_year = _cycle_year_bounds(cycle)
        final_cycle["nhanes_cycle"] = cycle
        final_cycle["cycle_start_year"] = start_year
        final_cycle["cycle_end_year"] = end_year
        cycle_slug = _sanitize_cycle_name(cycle)
        cycle_output = by_cycle_dir / f"nhanes_diabetes_{cycle_slug}.csv"
        final_cycle.to_csv(cycle_output, index=False)

        summary_rows.append(
            {
                "cycle": cycle,
                "statut": "ok",
                "nb_lignes": len(final_cycle),
                "nb_colonnes": len(final_cycle.columns),
                "nb_colonnes_manquantes": len(missing_cols),
                "colonnes_manquantes": ",".join(missing_cols),
                "fichier_sortie": str(cycle_output),
            }
        )
        missingness_rows.extend(cycle_missingness_rows(cycle, final_cycle))
        labels_rows.extend(label_report_rows(cycle, final_cycle))

        print(
            f"[OK] {cycle}: saved {cycle_output} "
            f"(rows={len(final_cycle)}, cols={len(final_cycle.columns)})"
        )
        print(f"[OK] {cycle}: columns available ({len(ok_cols)}): {ok_cols}")
        if missing_cols:
            print(f"[WARN] {cycle}: missing columns ({len(missing_cols)}): {missing_cols}")
        else:
            print(f"[OK] {cycle}: no missing columns in target schema.")

        if WRITE_CONCATENATED:
            if CONCAT_INCLUDE_CYCLE_COLUMN:
                concat_frames.append(final_cycle)
            else:
                concat_frames.append(final_cycle.drop(columns=["nhanes_cycle"], errors="ignore"))

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_FILE, index=False)
    print(f"[OK] Rapport cycles enregistre: {SUMMARY_FILE}")

    if missingness_rows:
        missing_df = pd.DataFrame(missingness_rows)
        missing_df.to_csv(MISSINGNESS_FILE, index=False)
        print(f"[OK] Rapport completude enregistre: {MISSINGNESS_FILE}")
    else:
        print("[WARN] Rapport completude non ecrit (aucune donnee).")

    if WRITE_CONCATENATED:
        if concat_frames:
            concat_df = pd.concat(concat_frames, ignore_index=True)
            concat_df.to_csv(CONCAT_OUTPUT_CSV, index=False)
            print(
                f"[OK] Concatenated dataset saved: {CONCAT_OUTPUT_CSV} "
                f"(rows={len(concat_df)}, cols={len(concat_df.columns)})"
            )
        else:
            print("[WARN] Concatenation requested but no data was available.")
    else:
        print("[INFO] Concatenated output disabled (WRITE_CONCATENATED=False).")

    labels_df = pd.DataFrame(labels_rows)
    labels_df.to_csv(LABEL_REPORT_FILE, index=False)
    print(f"[OK] Rapport cibles diabetes enregistre: {LABEL_REPORT_FILE}")

    write_provenance_file(PROVENANCE_FILE)
    print(f"[OK] Traceabilite colonnes enregistree: {PROVENANCE_FILE}")
    write_label_trace_file(LABEL_TRACE_FILE)
    print(f"[OK] Traceabilite cibles diabetes enregistree: {LABEL_TRACE_FILE}")


if __name__ == "__main__":
    main()
