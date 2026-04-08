from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# Script d'importation des données NHANES à partir du site d'origine
import tools.nhanes_dataset_retrieval as nhanes_retrieval

# region Init
# =========================
# Initialisation du pipeline
# =========================

# Tous les runs, fichiers et rapports sont stockés dans des sous-dossiers de work/
ROOT_DIR = Path(__file__).resolve().parent
WORK_ROOT_DIR = ROOT_DIR / "work"
RUN_PREFIX = "pipeline_monitoring_data_models"

# On applique les mêmes paramètres que dans le notebook pour pouvoir comparer les résultats.
CONST_RANDOM_SEED = 42
TEST_SIZE = 0.2
VALIDATION_SIZE_FROM_TRAIN_FULL = 0.25

# On considère que MLflow tourne en local avec les fichiers dans mlruns/
MLFLOW_TRACKING_URI = f"file:{(ROOT_DIR / 'mlruns').as_posix()}"
MLFLOW_EXPERIMENT_PIPELINE = "pipeline_monitoring_data_models"
MLFLOW_EXPERIMENT_BASIC = "nhanes_basic_diabetes_risk"
MLFLOW_EXPERIMENT_BIO = "nhanes_bio_diabetes_diagnosed"

# Dataset brut "officiel" versionne dans Git pour la rejouabilite du projet
REPO_RAW_DATASET = ROOT_DIR / "data" / "nhanes_all_cycles.csv"

# Dataset brut de travail pour le pipeline, versionne via DVC uniquement
LATEST_PIPELINE_RAW_DATASET = ROOT_DIR / "data" / "generated" / "nhanes_all_cycles_pipeline.csv"

# On considère un DVC qui tourne en local avec le cache dans .dvc/
LATEST_BASIC_PARQUET = ROOT_DIR / "data" / "processed" / "nhanes_basic.parquet"
LATEST_BIO_PARQUET = ROOT_DIR / "data" / "processed" / "nhanes_bio.parquet"
DVC_SITE_CACHE_DIR = ROOT_DIR / ".dvc" / "tmp"
DVC_EXECUTABLE_CANDIDATES = [
    ROOT_DIR / ".venv313" / "Scripts" / "dvc.exe",
    ROOT_DIR / ".venv" / "Scripts" / "dvc.exe",
]

# Métriques pour comparer les performances du modèle évalué avec celui de référence
COMPARISON_METRICS = ["threshold", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "positive_rate",]


# Constantes pour la détection de drift
PERFORMANCE_DROP_THRESHOLDS = {
    "warning": {
        "accuracy": 0.01, "precision": 0.02, "recall": 0.02, "f1": 0.02, "roc_auc": 0.01,
        "pr_auc": 0.02, "positive_rate": 0.03},
    "critical": {
        "accuracy": 0.03, "precision": 0.05, "recall": 0.05, "f1": 0.05, "roc_auc": 0.03,
        "pr_auc": 0.05, "positive_rate": 0.08},
}
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
PSI_BIN_COUNT = 10
PSI_EPSILON = 1e-6
DRIFT_EXCLUDED_COLUMNS = {"cycle_end_year"}
DRIFT_CATEGORICAL_COLUMNS = { "gender", "family_history", "smoker", "physical_activity_level"}

# Constantes pour la création de jeux de données déviants
# (provoquant un drift et une baisse de performance des modèles)
DEVIANT_DATA_RANDOM_SEED = 42
DEVIANT_DATA_REPLACEMENT_FRACTION = 0.75
DEVIANT_DATA_CONFIG = {
    "basic": {
        "bmi": {
            "fraction": DEVIANT_DATA_REPLACEMENT_FRACTION,
            "value": 60.0,
            "strategy": "constant_high_value",
        },
    },
    "bio": {
        "hba1c": {
            "fraction": DEVIANT_DATA_REPLACEMENT_FRACTION,
            "value": 14.0,
            "strategy": "constant_high_value",
        },
    },
}
def make_run_dir() -> Path:
    """Création du dossier de travail pour ce run, avec un timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = WORK_ROOT_DIR / f"{RUN_PREFIX}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def configure_retrieval_paths(run_dir: Path) -> Path:
    '''
        Initialisation des dossiers pour la récupération des données NHANES.
        Le script de récupération des données NHANES produit un certain nombre de fichiers
        intermédiaires (cycles individuels, traçabilité, etc).
    '''
    nhanes_root = run_dir / "nhanes"
    nhanes_retrieval.OUTPUT_ROOT_DIR = nhanes_root.as_posix()
    nhanes_retrieval.BY_CYCLE_DIR = (nhanes_root / "by_cycle").as_posix()
    nhanes_retrieval.SUMMARY_FILE = (nhanes_root / "cycle_summary.csv").as_posix()
    nhanes_retrieval.MISSINGNESS_FILE = (nhanes_root / "cycle_missingness.csv").as_posix()
    nhanes_retrieval.PROVENANCE_FILE = (nhanes_root / "column_provenance.csv").as_posix()
    nhanes_retrieval.LABEL_TRACE_FILE = (nhanes_root / "tracabilite_cibles_diabetes.csv").as_posix()
    nhanes_retrieval.LABEL_REPORT_FILE = (nhanes_root / "rapport_cibles_diabetes.csv").as_posix()
    nhanes_retrieval.CONCAT_OUTPUT_CSV = (run_dir / "nhanes_all_cycles.csv").as_posix()
    nhanes_retrieval.CACHE_DIR = (run_dir / "raw_cache" / "nhanes").as_posix()
    nhanes_retrieval.WRITE_CONCATENATED = True
    return Path(nhanes_retrieval.CONCAT_OUTPUT_CSV)

#endregion


# region Acquisition 
# =========================
# Acquisition et feature engineering
# =========================
 
def run_nhanes_retrieval(run_dir: Path) -> Path:
    """Récupération du dataset NHANES brut au format CSV."""
    raw_csv_path = configure_retrieval_paths(run_dir)
    print("[INFO] Starting NHANES retrieval...")
    nhanes_retrieval.main()
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"NHANES concatenated dataset not found: {raw_csv_path}")
    print(f"[OK] NHANES retrieval complete: {raw_csv_path}")
    return raw_csv_path


def datasets_feature_engineering(df_nhanes_brut: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    '''
        Code de feature engineering pour transformer le dataset brut et créer les deux datasets
        cleans, basic et biomarqueurs.
        Le code est le même que celui utilisé dans le notebook.
    '''
    # filtrage des cycles et des enfants
    df_temp = df_nhanes_brut[(df_nhanes_brut["cycle_end_year"] > 2006)
                             & (df_nhanes_brut["nhanes_cycle"] != "2021-2023")
                             & (df_nhanes_brut["age"] > 18)].copy()

    # suppression des colonnes inutiles
    df_temp.drop(columns=["patient_id", "retinopathy_score", "diabetes_type",
                          "diabetes_cause", "blood_pressure", "cholesterol_total",
                          "cycle_start_year", "nhanes_cycle"], inplace=True)

    # Gestion de valeurs spécifiques pour certaines variables.
    df_temp.loc[df_temp["blood_pressure_diastolic"] < 20, "blood_pressure_diastolic"] = np.nan
    # smoker, activity_level, family_history : on crée une catégorie unknown avec pour valeur 3.
    df_temp["smoker"] = df_temp["smoker"].replace({7: 3, 9: 3}).fillna(3)
    df_temp["physical_activity_level"] = df_temp["physical_activity_level"].replace({7: 3, 9: 3}).fillna(3)
    df_temp["family_history"] = df_temp["family_history"].fillna(3)

    # Création des deux datasets.
    df_nhanes_basic = df_temp
    df_nhanes_bio = df_temp.copy()

    # Finalisation du dataset basique
    df_nhanes_basic.drop(columns=["glucose_level", "hba1c", "triglycerides", "diabetes_diagnosed"], inplace=True)
    df_nhanes_basic = df_nhanes_basic.dropna(subset=["diabetes_risk"])

    # Finalisation du dataset biomarqueurs
    df_nhanes_bio.drop(columns=["diabetes_risk"], inplace=True)
    df_nhanes_bio = df_nhanes_bio[df_nhanes_bio["diabetes_diagnosed"].isin([1, 2])]
    df_nhanes_bio["diabetes_diagnosed"] = df_nhanes_bio["diabetes_diagnosed"].map({1: 1, 2: 0})
    df_nhanes_bio = df_nhanes_bio.dropna(subset=["glucose_level", "triglycerides", "hba1c"])

    return df_nhanes_basic, df_nhanes_bio

# endregion


# region Preprocessing
# =========================
# Preprocessing des données
# =========================

class GroupMedianImputer(BaseEstimator, TransformerMixin):
    '''
        Classe d'imputation custom pour imputer par la médiane et par sous-groupes de genre et
        de tranches d'âge.
        C'est le même code qui est utilisé dans le notebook pour le preprocessing.
    '''
    def __init__(self, target_cols, gender_col="gender", age_col="age"):
        self.target_cols = target_cols
        self.gender_col = gender_col
        self.age_col = age_col

    def _make_age_group(self, age_series):
        """Renvoie une colonne contenant une classe d'âge pour chaque âge de la série."""
        return pd.cut(age_series, bins=[18, 40, 60, np.inf], labels=["18-39", "40-59", "60+"], right=False)

    def fit(self, X, y=None):
        """Calcule les médianes par (genre + classe d'âge) pour chaque colonne cible."""
        X = X.copy()
        X["age_group"] = self._make_age_group(X[self.age_col])

        self.group_medians_ = {}
        self.global_medians_ = {}

        for col in self.target_cols:
            self.group_medians_[col] = (X.groupby([self.gender_col, "age_group"], observed=False)[col].median().to_dict())
            self.global_medians_[col] = X[col].median()

        return self

    def transform(self, X):
        """Affecte la médiane du sous-groupe à toutes les cellules nulles des colonnes cibles."""
        X = X.copy()
        X["age_group"] = self._make_age_group(X[self.age_col])

        for col in self.target_cols:
            missing_mask = X[col].isna()

            X.loc[missing_mask, col] = X.loc[missing_mask].apply(
                lambda row: self.group_medians_[col]
                    .get((row[self.gender_col], row["age_group"]), self.global_medians_[col]),
                axis=1
            )

        return X.drop(columns=["age_group"])


def build_preprocessor_basic() -> Pipeline:
    '''
        Preprocessor pour transformer le dataset basic clean en quelque chose d'exploitable
        par le modèle.
        C'est le même code que celui utilisé dans le notebook pour le preprocessing.
    '''
    num_cols_basic = ["age", "bmi", "blood_pressure_systolic", "blood_pressure_diastolic", "cholesterol"]
    impute_cols_basic = ["blood_pressure_systolic", "blood_pressure_diastolic", "bmi", "cholesterol"]

    preprocessor_basic = Pipeline([
        ("group_median_imputer", GroupMedianImputer(target_cols=impute_cols_basic)),
        ("column_transformer",
            ColumnTransformer(
                transformers=[
                    ("scaler", RobustScaler(), num_cols_basic),
                    ("gender", OneHotEncoder(categories=[[1, 2]], drop=[2],
                                             feature_name_combiner=lambda col, val: "is_male"),
                                            ["gender"]),
                    ("family_history", OneHotEncoder(categories=[[0, 1, 3]], drop=[3],
                                                     feature_name_combiner=lambda col, val: f"{col}_{'yes' if val == 1 else 'no'}"),
                                                    ["family_history"]),
                    ("smoker", OneHotEncoder(categories=[[1, 2, 3]], drop=[3],
                                             feature_name_combiner=lambda col, val: f"{col}_{'yes' if val == 1 else 'no'}"),
                                        ["smoker"]),
                    ("physical_activity_level", OneHotEncoder(categories=[[1, 2, 3]], drop=[3],
                                                             feature_name_combiner=lambda col, val: f"{col}_{'yes' if val == 1 else 'no'}"),
                                                            ["physical_activity_level"])
                ],
                verbose_feature_names_out=False
            )
        )
    ])
    return preprocessor_basic


def build_preprocessor_bio() -> Pipeline:
    '''
        Preprocessor pour transformer le dataset biomarqueurs clean en quelque chose d'exploitable
        par le modèle.
        C'est le même code que celui utilisé dans le notebook pour le preprocessing.
    '''
    num_cols_bio = ["age", "bmi", "blood_pressure_systolic", "blood_pressure_diastolic", "cholesterol", "glucose_level", "hba1c", "triglycerides"]
    impute_cols_bio = ["blood_pressure_systolic", "blood_pressure_diastolic", "bmi", "cholesterol"]

    preprocessor_bio = Pipeline([
        ("group_median_imputer", GroupMedianImputer(target_cols=impute_cols_bio)),
        ("column_transformer",
            ColumnTransformer(
                transformers=[
                    ("scaler", RobustScaler(), num_cols_bio),
                    ("gender", OneHotEncoder(categories=[[1, 2]], drop=[2],
                                             feature_name_combiner=lambda col, val: "is_male"),
                                            ["gender"]),
                    ("family_history", OneHotEncoder(categories=[[0, 1, 3]], drop=[3],
                                                     feature_name_combiner=lambda col, val: f"{col}_{'yes' if val == 1 else 'no'}"),
                                                    ["family_history"]),
                    ("smoker", OneHotEncoder(categories=[[1, 2, 3]], drop=[3],
                                             feature_name_combiner=lambda col, val: f"{col}_{'yes' if val == 1 else 'no'}"),
                                        ["smoker"]),
                    ("physical_activity_level", OneHotEncoder(categories=[[1, 2, 3]], drop=[3],
                                                             feature_name_combiner=lambda col, val: f"{col}_{'yes' if val == 1 else 'no'}"),
                                                            ["physical_activity_level"])
                ],
                verbose_feature_names_out=False
            )
        )
    ])
    return preprocessor_bio


def split_dataset_for_training(dataset: pd.DataFrame, target_col: str) -> dict[str, Any]:
    '''
        Split du dataset en train, validation et test, de la même manière que dans le notebook.
    '''
    X = dataset.drop(columns=[target_col, "cycle_end_year"], errors="ignore")
    y = dataset[target_col]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=CONST_RANDOM_SEED,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE_FROM_TRAIN_FULL,
        random_state=CONST_RANDOM_SEED,
        stratify=y_train_full,
    )

    test_dataset = dataset.loc[X_test.index].copy()

    return {
        "X_train_full": X_train_full,
        "X_test": X_test,
        "y_train_full": y_train_full,
        "y_test": y_test,
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val,
        "test_dataset": test_dataset,
    }


def run_preprocessing_preview(
    basic_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    run_dir: Path,
) -> Path:
    '''
        Artefact léger de contrôle technique :
        on vérifie que les preprocessors notebook-based tournent bien et on sauvegarde
        les shapes/features générées.
    '''
    preprocessor_basic = build_preprocessor_basic()
    preprocessor_bio = build_preprocessor_bio()

    X_basic = basic_df.drop(columns=["diabetes_risk", "cycle_end_year"])
    X_bio = bio_df.drop(columns=["diabetes_diagnosed", "cycle_end_year"])

    X_basic_prepared = preprocessor_basic.fit_transform(X_basic)
    X_bio_prepared = preprocessor_bio.fit_transform(X_bio)

    preview = {
        "basic_input_shape": list(X_basic.shape),
        "basic_prepared_shape": list(X_basic_prepared.shape),
        "basic_feature_names": preprocessor_basic.named_steps["column_transformer"].get_feature_names_out().tolist(),
        "bio_input_shape": list(X_bio.shape),
        "bio_prepared_shape": list(X_bio_prepared.shape),
        "bio_feature_names": preprocessor_bio.named_steps["column_transformer"].get_feature_names_out().tolist(),
    }

    preview_path = run_dir / "preprocessing_preview.json"
    preview_path.write_text(json.dumps(preview, indent=2, ensure_ascii=True), encoding="utf-8")
    return preview_path


# endregion


# region data versioning
# =========================
# Sauvegarde et versioning des datasets, sur disque puis dans DVC
# =========================

def save_processed_datasets(
    basic_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    run_dir: Path,
) -> tuple[Path, Path]:
    """Sauvegarde des datasets transformés au format parquet, dans le dossier du run."""
    processed_dir = run_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    basic_path = processed_dir / "nhanes_basic.parquet"
    bio_path = processed_dir / "nhanes_bio.parquet"
    basic_df.to_parquet(basic_path, index=False)
    bio_df.to_parquet(bio_path, index=False)

    LATEST_PIPELINE_RAW_DATASET.parent.mkdir(parents=True, exist_ok=True)
    LATEST_BASIC_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "nhanes_all_cycles.csv", LATEST_PIPELINE_RAW_DATASET)
    shutil.copy2(basic_path, LATEST_BASIC_PARQUET)
    shutil.copy2(bio_path, LATEST_BIO_PARQUET)

    return basic_path, bio_path


def resolve_dvc_command() -> list[str] | None:
    '''
        Permet de trouver une installation de DVC pour pouvoir tracker les nouveaux datasets.
    '''
    for candidate in DVC_EXECUTABLE_CANDIDATES:
        if candidate.exists():
            return [candidate.as_posix()]

    dvc_from_path = shutil.which("dvc")
    if dvc_from_path:
        return [dvc_from_path]

    return None


def build_dvc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["DVC_SITE_CACHE_DIR"] = DVC_SITE_CACHE_DIR.as_posix()
    return env


def try_run_dvc_add(paths: list[Path], run_dir: Path) -> dict[str, Any]:
    '''
        Ajout des nouveaux datasets à DVC.
    '''
    dvc_command = resolve_dvc_command()
    if dvc_command is None:
        return {"status": "skipped", "reason": "dvc command not found"}

    tracked_files = [path for path in paths if path.exists()]
    if not tracked_files:
        return {"status": "skipped", "reason": "no files to track"}

    try:
        subprocess.run(
            [*dvc_command, "add", *[path.as_posix() for path in tracked_files]],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
            env=build_dvc_env(),
        )
        return {
            "status": "ok",
            "tracked_files": [path.as_posix() for path in tracked_files],
            "dvc_command": dvc_command[0],
            "dvc_site_cache_dir": DVC_SITE_CACHE_DIR.as_posix(),
        }
    except subprocess.CalledProcessError as exc:
        error_path = run_dir / "dvc_error.log"
        error_path.write_text(exc.stderr or exc.stdout or str(exc), encoding="utf-8")
        return {
            "status": "error",
            "reason": "dvc add failed",
            "log": error_path.as_posix(),
            "dvc_command": dvc_command[0],
            "dvc_site_cache_dir": DVC_SITE_CACHE_DIR.as_posix(),
        }



# endregion


# region MLflow
# =========================
# Gestion de MLflow
# =========================

def get_mlflow_client() -> MlflowClient:
    ''' Connexion au MLflow local. '''
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)


def get_experiment_id_by_name(client: MlflowClient, experiment_name: str) -> str:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {experiment_name}")
    return experiment.experiment_id


def find_latest_run(client: MlflowClient, experiment_name: str, run_name_prefix: str) -> tuple[str, str]:
    '''
        Va permettre de récupérer les modèles de référence.
        On récupère le dernier run avec le nom de notre modèle final.
    '''
    experiment_id = get_experiment_id_by_name(client, experiment_name)
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=200,
    )

    for run in runs:
        run_name = run.data.tags.get("mlflow.runName", "")
        if run_name.startswith(run_name_prefix):
            return experiment_id, run.info.run_id

    raise RuntimeError(f"No MLflow run found in {experiment_name} with prefix '{run_name_prefix}'.")


def load_model_from_run(experiment_id: str, run_id: str) -> tuple[Any, Path]:
    '''
        Charge un run particulier pour avoir accès au modèle ainsi qu'aux métriques et au threshold.
    '''
    outputs_dir = ROOT_DIR / "mlruns" / experiment_id / run_id / "outputs"
    model_output_dirs = sorted([p for p in outputs_dir.iterdir() if p.is_dir() and p.name.startswith("m-")])
    if not model_output_dirs:
        raise RuntimeError(f"No model output directory found for run {run_id}.")

    model_id = model_output_dirs[0].name
    model_artifacts_dir = ROOT_DIR / "mlruns" / experiment_id / "models" / model_id / "artifacts"
    if not model_artifacts_dir.exists():
        raise RuntimeError(f"MLflow model artifacts not found: {model_artifacts_dir}")

    model_uri = f"file:{model_artifacts_dir.as_posix()}"
    model = mlflow.sklearn.load_model(model_uri)
    return model, model_artifacts_dir


def get_run_name(client: MlflowClient, run_id: str) -> str:
    run = client.get_run(run_id)
    return run.data.tags.get("mlflow.runName", run_id)


def get_threshold_for_run(client: MlflowClient, run_id: str) -> float:
    run = client.get_run(run_id)
    threshold_raw = run.data.params.get("threshold")
    if threshold_raw is None:
        return 0.5
    try:
        return float(threshold_raw)
    except ValueError:
        return 0.5


def get_reference_metrics_for_run(client: MlflowClient, run_id: str) -> dict[str, float]:
    run = client.get_run(run_id)
    metrics = run.data.metrics
    support_neg = float(metrics.get("support_neg", 0.0))
    support_pos = float(metrics.get("support_pos", 0.0))
    predicted_positive = float(metrics.get("tp", 0.0) + metrics.get("fp", 0.0))
    total_rows = support_neg + support_pos

    reference_metrics = {
        "threshold": get_threshold_for_run(client, run_id),
        "accuracy": float(metrics.get("accuracy", np.nan)),
        "precision": float(metrics.get("precision_pos", np.nan)),
        "recall": float(metrics.get("recall_pos", np.nan)),
        "f1": float(metrics.get("f1_pos", np.nan)),
        "roc_auc": float(metrics.get("roc_auc", np.nan)),
        "pr_auc": float(metrics.get("pr_auc", np.nan)),
    }
    if total_rows > 0:
        reference_metrics["positive_rate"] = predicted_positive / total_rows
    else:
        reference_metrics["positive_rate"] = float("nan")

    return reference_metrics


def load_reference_model_bundle(
    client: MlflowClient,
    experiment_name: str,
    run_name_prefix: str,
) -> dict[str, Any]:
    experiment_id, run_id = find_latest_run(client, experiment_name, run_name_prefix)
    model, model_artifacts_dir = load_model_from_run(experiment_id, run_id)
    return {
        "experiment_id": experiment_id,
        "run_id": run_id,
        "run_name": get_run_name(client, run_id),
        "model": model,
        "model_artifacts_dir": model_artifacts_dir,
        "threshold": get_threshold_for_run(client, run_id),
        "reference_metrics": get_reference_metrics_for_run(client, run_id),
    }


def load_reference_model_bundles(client: MlflowClient) -> dict[str, dict[str, Any]]:
    '''
        Chargement des modèles de référence pour pouvoir les évaluer sur les nouveaux datasets.
    '''
    return {
        "basic": load_reference_model_bundle(client, MLFLOW_EXPERIMENT_BASIC, "basic_final_"),
        "bio": load_reference_model_bundle(client, MLFLOW_EXPERIMENT_BIO, "bio_final_"),
    }


def log_pipeline_run_to_mlflow(
    run_dir: Path,
    raw_csv_path: Path,
    basic_path: Path,
    bio_path: Path,
    preprocessing_preview_path: Path,
    basic_eval: dict[str, Any],
    bio_eval: dict[str, Any],
    dvc_status: dict[str, Any],
) -> None:
    '''
        Enregistre le run dans MLflow. On enregistre les résultats obtenus après l'évaluation
        des deux modèles de référence sur les nouveaux datasets.
    '''
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_PIPELINE)

    with mlflow.start_run(run_name=run_dir.name):
        mlflow.set_tags(
            {
                "stage": "offline_pipeline",
                "status": "poc",
                "dataset": "NHANES",
            }
        )
        mlflow.log_params(
            {
                "raw_csv_path": raw_csv_path.as_posix(),
                "basic_parquet_path": basic_path.as_posix(),
                "bio_parquet_path": bio_path.as_posix(),
                "dvc_status": dvc_status.get("status", "unknown"),
            }
        )

        for key, value in basic_eval["metrics"].items():
            mlflow.log_metric(f"basic_{key}", value)
        for key, value in bio_eval["metrics"].items():
            mlflow.log_metric(f"bio_{key}", value)

        mlflow.log_artifact((run_dir / "report.md").as_posix(), artifact_path="pipeline")
        mlflow.log_artifact((run_dir / "summary.json").as_posix(), artifact_path="pipeline")
        mlflow.log_artifact(preprocessing_preview_path.as_posix(), artifact_path="pipeline")


# endregion


# region Evaluate
# =========================
# Évaluation des modèles avec les nouvelles données
# =========================

def evaluate_model(
    model: Any,
    dataset: pd.DataFrame,
    target_col: str,
    threshold: float,
) -> dict[str, Any]:
    '''
        Lance l'évaluation du modèle sur le jeu de test donné, en utilisant le threshold donné.
        Renvoie les métriques, rapport de classification et matrice de confusion.
    '''
    X = dataset.drop(columns=[target_col, "cycle_end_year"], errors="ignore")
    y = dataset[target_col].astype(int)

    y_score = model.predict_proba(X)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    metrics = {
        "rows": int(len(dataset)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_score)),
        "pr_auc": float(average_precision_score(y, y_score)),
        "positive_rate": float(np.mean(y_pred)),
    }

    report = classification_report(y, y_pred, digits=4, zero_division=0)
    matrix = confusion_matrix(y, y_pred).tolist()

    return {
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": matrix,
    }


def evaluate_model_against_reference(
    model_bundle: dict[str, Any],
    dataset: pd.DataFrame,
    target_col: str,
    evaluation_scope: str,
) -> dict[str, Any]:
    '''
        On évalue le modèle de référence sur le nouveau dataset et on compare les métriques
        obtenues avec celles du modèle de référence.
    '''
    evaluation = evaluate_model(
        model=model_bundle["model"],
        dataset=dataset,
        target_col=target_col,
        threshold=model_bundle["threshold"],
    )
    evaluation["reference_run_name"] = model_bundle["run_name"]
    evaluation["reference_run_id"] = model_bundle["run_id"]
    evaluation["reference_metrics"] = model_bundle["reference_metrics"]
    evaluation["evaluation_scope"] = evaluation_scope
    evaluation["comparison"] = compare_metrics(
        reference_metrics=model_bundle["reference_metrics"],
        current_metrics=evaluation["metrics"],
    )
    return evaluation


# endregion





# region Orchestration
# =========================
# Helpers d'évaluation, de monitoring et d'exécution du pipeline
# =========================

def evaluate_reference_models_on_current_datasets(
    model_bundles: dict[str, dict[str, Any]],
    basic_split: dict[str, Any],
    bio_split: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        "basic": evaluate_model_against_reference(
            model_bundle=model_bundles["basic"],
            dataset=basic_split["test_dataset"],
            target_col="diabetes_risk",
            evaluation_scope="test_split_notebook_seed_42",
        ),
        "bio": evaluate_model_against_reference(
            model_bundle=model_bundles["bio"],
            dataset=bio_split["test_dataset"],
            target_col="diabetes_diagnosed",
            evaluation_scope="test_split_notebook_seed_42",
        ),
    }

def force_single_thread_inference(model: Any) -> Any:
    '''
        Force l'inférence mono-thread pour éviter certains problèmes locaux Windows/joblib
        observés pendant les démonstrations.
    '''
    if hasattr(model, "steps"):
        for _, step in model.steps:
            if hasattr(step, "n_jobs"):
                step.n_jobs = 1
            if hasattr(step, "estimators_"):
                for estimator in step.estimators_:
                    if hasattr(estimator, "n_jobs"):
                        estimator.n_jobs = 1
    elif hasattr(model, "n_jobs"):
        model.n_jobs = 1
    return model

# endregion


# region Mode déviant
# =========================
# Mode deviant pour pouvoir produire des runs avec des problèmes
# On insère des données abérrantes en nombre dans le dataset pour créer du drift et des baisses
# de performance
# =========================

def parse_pipeline_arguments() -> Any:
    '''
        Le mode déviant s'active avec un paramètre du script du pipeline.
    '''
    import argparse

    parser = argparse.ArgumentParser(description="Run the NHANES offline retrieve/train pipeline.")
    parser.add_argument(
        "--deviant-data",
        action="store_true",
        help=(
            "Inject a controlled drift by replacing a large share of key numeric values "
            "with extreme high values in the rebuilt datasets."
        ),
    )
    return parser.parse_args()


def apply_constant_replacement_fraction(
    series: pd.Series,
    fraction: float,
    replacement_value: float,
    random_seed: int,
) -> pd.Series:
    '''
        Remplace une partie de la colonne par une valeur aberrante.
    '''
    if fraction <= 0:
        return series

    candidate_index = series.dropna().index
    if len(candidate_index) == 0:
        return series

    sample_size = max(1, int(len(candidate_index) * fraction))
    sampled_index = series.loc[candidate_index].sample(n=sample_size, random_state=random_seed).index
    updated = series.copy()
    updated.loc[sampled_index] = replacement_value
    return updated


def create_deviant_datasets(
    basic_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    random_seed: int = DEVIANT_DATA_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    '''
        Modifie les datasets basic et bio pour les dégrader.
        On remplace une forte proportion de variables numériques clés par des valeurs aberrantes.
        Le run provoquera alors du drift et un baisse de performance.
    '''
    deviant_basic_df = basic_df.copy()
    deviant_bio_df = bio_df.copy()
    applied_changes: dict[str, Any] = {"basic": {}, "bio": {}}

    for dataset_name, dataset_df in {"basic": deviant_basic_df, "bio": deviant_bio_df}.items():
        for column_name, config in DEVIANT_DATA_CONFIG[dataset_name].items():
            if column_name not in dataset_df.columns:
                continue

            before_mean = float(dataset_df[column_name].mean()) if dataset_df[column_name].notna().any() else None
            before_std = float(dataset_df[column_name].std()) if dataset_df[column_name].notna().any() else None
            dataset_df[column_name] = apply_constant_replacement_fraction(
                dataset_df[column_name],
                fraction=config["fraction"],
                replacement_value=config["value"],
                random_seed=random_seed,
            )
            after_mean = float(dataset_df[column_name].mean()) if dataset_df[column_name].notna().any() else None
            after_std = float(dataset_df[column_name].std()) if dataset_df[column_name].notna().any() else None
            applied_changes[dataset_name][column_name] = {
                "strategy": config["strategy"],
                "configured_fraction": config["fraction"],
                "replacement_value": config["value"],
                "before_mean": before_mean,
                "after_mean": after_mean,
                "before_std": before_std,
                "after_std": after_std,
            }

    return deviant_basic_df, deviant_bio_df, applied_changes


def load_previous_dataset_snapshots() -> dict[str, pd.DataFrame | None]:
    snapshots: dict[str, pd.DataFrame | None] = {"basic": None, "bio": None}
    if LATEST_BASIC_PARQUET.exists():
        snapshots["basic"] = pd.read_parquet(LATEST_BASIC_PARQUET)
    if LATEST_BIO_PARQUET.exists():
        snapshots["bio"] = pd.read_parquet(LATEST_BIO_PARQUET)
    return snapshots


def retrieve_or_reuse_raw_dataset(run_dir: Path) -> Path:
    try:
        return run_nhanes_retrieval(run_dir)
    except FileNotFoundError:
        fallback_candidates = [LATEST_PIPELINE_RAW_DATASET, REPO_RAW_DATASET]
        for source_path in fallback_candidates:
            if source_path.exists():
                fallback_path = run_dir / "nhanes_all_cycles.csv"
                shutil.copy2(source_path, fallback_path)
                print(f"[WARN] NHANES retrieval unavailable, reusing latest local raw dataset: {fallback_path}")
                return fallback_path
        raise


def prepare_datasets_for_run(run_dir: Path, deviant_data: bool = False) -> dict[str, Any]:
    previous_snapshots = load_previous_dataset_snapshots()
    raw_csv_path = retrieve_or_reuse_raw_dataset(run_dir)
    df_nhanes_brut = pd.read_csv(raw_csv_path)
    basic_df, bio_df = datasets_feature_engineering(df_nhanes_brut)
    monitoring_reference_snapshots = previous_snapshots
    deviant_data_summary = {"enabled": deviant_data, "applied_changes": {}}

    if deviant_data:
        monitoring_reference_snapshots = {
            "basic": basic_df.copy(),
            "bio": bio_df.copy(),
        }
        basic_df, bio_df, applied_changes = create_deviant_datasets(basic_df, bio_df)
        deviant_data_summary["applied_changes"] = applied_changes

    basic_path, bio_path = save_processed_datasets(basic_df, bio_df, run_dir)
    preprocessing_preview_path = run_preprocessing_preview(basic_df, bio_df, run_dir)
    basic_split = split_dataset_for_training(basic_df, "diabetes_risk")
    bio_split = split_dataset_for_training(bio_df, "diabetes_diagnosed")
    return {
        "raw_csv_path": raw_csv_path,
        "basic_df": basic_df,
        "bio_df": bio_df,
        "basic_split": basic_split,
        "bio_split": bio_split,
        "basic_path": basic_path,
        "bio_path": bio_path,
        "preprocessing_preview_path": preprocessing_preview_path,
        "previous_snapshots": monitoring_reference_snapshots,
        "deviant_data_summary": deviant_data_summary,
    }

# endregion


# region Drift et perfs
# =========================
# Fonctions de détection de dérives de données et de baisse de performance des modèles
# =========================


def assess_performance_status(comparison: dict[str, dict[str, float | None]]) -> dict[str, Any]:
    '''
        Pour détecter un drift, on compare les valeurs avec les références et on regarde si la différence,
        le delta, dépasse un certain seuil (définit dans les constantes en haut du fichier)
    '''
    findings: list[dict[str, Any]] = []
    status = "ok"

    for metric_name in PERFORMANCE_DROP_THRESHOLDS["critical"]:
        delta = comparison.get(metric_name, {}).get("delta")
        if delta is None:
            continue

        if metric_name == "positive_rate":
            if abs(delta) >= PERFORMANCE_DROP_THRESHOLDS["critical"][metric_name]:
                severity = "critical"
            elif abs(delta) >= PERFORMANCE_DROP_THRESHOLDS["warning"][metric_name]:
                severity = "warning"
            else:
                severity = None
        else:
            if delta <= -PERFORMANCE_DROP_THRESHOLDS["critical"][metric_name]:
                severity = "critical"
            elif delta <= -PERFORMANCE_DROP_THRESHOLDS["warning"][metric_name]:
                severity = "warning"
            else:
                severity = None

        if severity is not None:
            findings.append({"metric": metric_name, "delta": delta, "severity": severity})
            if severity == "critical":
                status = "critical"
            elif status != "critical":
                status = "warning"

    return {"status": status, "findings": findings}


def _safe_ratio(value: float, total: float) -> float:
    if total <= 0:
        return PSI_EPSILON
    return max(value / total, PSI_EPSILON)


def calculate_numeric_psi(reference_series: pd.Series, current_series: pd.Series) -> float | None:
    '''
        Cette fonction compare la distribution des valeurs courantes d'un colonne avec les valeurs 
        de référence. On regarde les différences par quantiles et également la différence de valeurs 
        manquantes. On effectue alors le calcul de la dérive.
    '''
    reference_numeric = pd.to_numeric(reference_series, errors="coerce")
    current_numeric = pd.to_numeric(current_series, errors="coerce")
    reference_non_null = reference_numeric.dropna()
    current_non_null = current_numeric.dropna()
    if reference_non_null.empty or current_non_null.empty:
        return None

    quantiles = np.linspace(0, 1, PSI_BIN_COUNT + 1)
    bin_edges = np.unique(np.quantile(reference_non_null, quantiles))
    if len(bin_edges) < 2:
        return 0.0

    reference_bins = pd.cut(reference_non_null, bins=bin_edges, include_lowest=True, duplicates="drop")
    current_bins = pd.cut(current_non_null, bins=bin_edges, include_lowest=True, duplicates="drop")

    reference_counts = reference_bins.value_counts(sort=False)
    current_counts = current_bins.value_counts(sort=False).reindex(reference_counts.index, fill_value=0)

    psi = 0.0
    ref_total = float(reference_counts.sum())
    cur_total = float(current_counts.sum())

    for interval in reference_counts.index:
        expected_pct = _safe_ratio(float(reference_counts.loc[interval]), ref_total)
        actual_pct = _safe_ratio(float(current_counts.loc[interval]), cur_total)
        psi += (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    reference_missing_pct = max(float(reference_numeric.isna().mean()), PSI_EPSILON)
    current_missing_pct = max(float(current_numeric.isna().mean()), PSI_EPSILON)
    psi += (current_missing_pct - reference_missing_pct) * np.log(current_missing_pct / reference_missing_pct)

    return float(psi)


def calculate_categorical_psi(reference_series: pd.Series, current_series: pd.Series) -> float | None:
    '''
        Cette fonction compare la distribution des valeurs courantes d'un colonne catégorielle 
        avec les valeurs de référence. La comparaison se fait catégorie par catégorie. Les valeurs
        manquantes sont affectées à une catégorie __MISSING__. On effectue alors le calcul de la dérive.
    '''
    reference_filled = reference_series.fillna("__MISSING__").astype(str)
    current_filled = current_series.fillna("__MISSING__").astype(str)
    categories = sorted(set(reference_filled.unique()).union(set(current_filled.unique())))
    if not categories:
        return None

    reference_counts = reference_filled.value_counts().reindex(categories, fill_value=0)
    current_counts = current_filled.value_counts().reindex(categories, fill_value=0)

    psi = 0.0
    ref_total = float(reference_counts.sum())
    cur_total = float(current_counts.sum())

    for category in categories:
        expected_pct = _safe_ratio(float(reference_counts.loc[category]), ref_total)
        actual_pct = _safe_ratio(float(current_counts.loc[category]), cur_total)
        psi += (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    return float(psi)


def should_use_categorical_psi(
    reference_series: pd.Series,
    current_series: pd.Series,
    column_name: str,
) -> bool:
    '''
        Pour adapter le calcul de drift selon qu'on a des valeurs continues ou discrètes
    '''
    if column_name in DRIFT_CATEGORICAL_COLUMNS:
        return True

    return (
        pd.api.types.is_object_dtype(reference_series)
        or pd.api.types.is_object_dtype(current_series)
        or isinstance(reference_series.dtype, pd.CategoricalDtype)
        or isinstance(current_series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(reference_series)
        or pd.api.types.is_bool_dtype(current_series)
    )


def calculate_feature_psi(reference_df: pd.DataFrame, current_df: pd.DataFrame, column_name: str) -> float | None:
    '''
        Calcul du drift d'une colonne 
    '''
    reference_series = reference_df[column_name]
    current_series = current_df[column_name]

    if should_use_categorical_psi(reference_series, current_series, column_name):
        return calculate_categorical_psi(reference_series, current_series)

    if pd.api.types.is_numeric_dtype(reference_series) and pd.api.types.is_numeric_dtype(current_series):
        return calculate_numeric_psi(reference_series, current_series)

    return calculate_categorical_psi(reference_series, current_series)


def assess_drift_status(reference_df: pd.DataFrame | None, current_df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    '''
        Fais le calcul de drift pour un dataset donné. Le calcul se fait sur une liste de colonnes à 
        surveillé, fixé dans les constantes. On prend les dérives maximum trouvées et on applique des seuils
        pour en sortir un status de drift, ok, warning ou critical (seuils définis dans les constantes)
    '''
    if reference_df is None:
        return {
            "status": "skipped",
            "reason": "no_reference_dataset_snapshot",
            "feature_psi": {},
            "top_drift_features": [],
        }

    candidate_columns = [
        column_name for column_name in current_df.columns
        if column_name in reference_df.columns and column_name not in {target_col, *DRIFT_EXCLUDED_COLUMNS}
    ]

    feature_psi: dict[str, float] = {}
    for column_name in candidate_columns:
        psi_value = calculate_feature_psi(reference_df, current_df, column_name)
        if psi_value is not None:
            feature_psi[column_name] = psi_value

    sorted_features = sorted(feature_psi.items(), key=lambda item: item[1], reverse=True)
    top_drift_features = [{"feature": feature_name, "psi": psi_value} for feature_name, psi_value in sorted_features[:5]]
    max_psi = max(feature_psi.values()) if feature_psi else 0.0

    if max_psi >= PSI_CRITICAL_THRESHOLD:
        status = "critical"
    elif max_psi >= PSI_WARNING_THRESHOLD:
        status = "warning"
    else:
        status = "ok"

    return {
        "status": status,
        "max_psi": max_psi,
        "feature_psi": feature_psi,
        "top_drift_features": top_drift_features,
    }

# endregion

# region Reports
# =========================
# Création des rapports du run
# =========================

def compare_metrics(reference_metrics: dict[str, float], current_metrics: dict[str, float]) -> dict[str, dict[str, float | None]]:
    '''
        Crée la base du rapport de comparaison entre le modèle évalué dans ce run et le
        modèle de référence.
    '''
    comparison: dict[str, dict[str, float | None]] = {}
    for metric_name in COMPARISON_METRICS:
        reference_value = reference_metrics.get(metric_name)
        current_value = current_metrics.get(metric_name)
        delta = None
        if reference_value is not None and current_value is not None:
            if not np.isnan(reference_value) and not np.isnan(current_value):
                delta = float(current_value - reference_value)
        comparison[metric_name] = {
            "reference": None if reference_value is None or np.isnan(reference_value) else float(reference_value),
            "current": None if current_value is None or np.isnan(current_value) else float(current_value),
            "delta": delta,
        }
    return comparison


def build_monitoring_results(
    dataset_artifacts: dict[str, Any],
    evaluations: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    '''
        Fais un résumé des dérives et baisses de performances observées, pour les rapports
    '''
    return {
        "basic": {
            "performance": assess_performance_status(evaluations["basic"]["comparison"]),
            "drift": assess_drift_status(
                reference_df=dataset_artifacts["previous_snapshots"]["basic"],
                current_df=dataset_artifacts["basic_df"],
                target_col="diabetes_risk",
            ),
        },
        "bio": {
            "performance": assess_performance_status(evaluations["bio"]["comparison"]),
            "drift": assess_drift_status(
                reference_df=dataset_artifacts["previous_snapshots"]["bio"],
                current_df=dataset_artifacts["bio_df"],
                target_col="diabetes_diagnosed",
            ),
        },
    }


def build_business_diagnostic(monitoring: dict[str, Any]) -> dict[str, str]:
    '''
        Interprétation 'human readable' du rapport de drift et performances
    '''
    performance = monitoring["performance"]
    drift = monitoring["drift"]
    performance_status = performance["status"]
    drift_status = drift["status"]

    if performance_status == "critical" or drift_status == "critical":
        return {
            "summary": "Risque eleve de degradation du service d'aide a la decision.",
            "action": "Bloquer la mise a disposition ou ouvrir une revue humaine avant tout usage operationnel.",
        }

    if performance_status == "warning" or drift_status == "warning":
        return {
            "summary": "Le comportement du modele s'ecarte de la reference et doit etre surveille de pres.",
            "action": "Lancer une verification des donnees, revoir les ecarts et confirmer que le modele reste exploitable.",
        }

    if drift_status == "skipped":
        return {
            "summary": "Aucune alerte de performance, mais le drift n'a pas pu etre evalue faute de reference dataset.",
            "action": "Conserver un snapshot de reference avant le prochain run pour activer la surveillance du drift.",
        }

    return {
        "summary": "Aucun signal de degradation notable n'a ete detecte sur ce run.",
        "action": "Le pipeline peut etre conserve en l'etat tout en poursuivant la surveillance reguliere.",
    }


def enrich_monitoring_with_diagnostic(monitoring_results: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    '''
        Rajoute l'étude de drift et performance aux résultats, pour les rapports
    '''
    for model_name in monitoring_results:
        monitoring_results[model_name]["business_diagnostic"] = build_business_diagnostic(monitoring_results[model_name])
    return monitoring_results


def write_report(
    run_dir: Path,
    raw_csv_path: Path,
    basic_path: Path,
    bio_path: Path,
    basic_eval: dict[str, Any],
    bio_eval: dict[str, Any],
    monitoring_results: dict[str, dict[str, Any]],
    deviant_data_summary: dict[str, Any],
) -> Path:
    '''
        Construction du rapport au format markdown contenant le résumé de toute l'exécution ainsi que le
        status
    '''
    def format_metric_value(value: float | None) -> str:
        if value is None:
            return "n/a"
        return f"{value:.6f}"

    def build_comparison_lines(title: str, evaluation: dict[str, Any]) -> list[str]:
        lines = [
            f"### Reference Comparison - {title}",
            "",
            f"- reference_run_name: `{evaluation['reference_run_name']}`",
            f"- reference_run_id: `{evaluation['reference_run_id']}`",
            f"- evaluation_scope: `{evaluation['evaluation_scope']}`",
            "",
            "| metric | reference | current | delta |",
            "|--|--:|--:|--:|",
        ]
        for metric_name in COMPARISON_METRICS:
            comparison = evaluation["comparison"][metric_name]
            lines.append(
                f"| {metric_name} | {format_metric_value(comparison['reference'])} | "
                f"{format_metric_value(comparison['current'])} | {format_metric_value(comparison['delta'])} |"
            )
        lines.append("")
        return lines

    def build_monitoring_lines(title: str, monitoring: dict[str, Any]) -> list[str]:
        performance = monitoring["performance"]
        drift = monitoring["drift"]
        diagnostic = monitoring["business_diagnostic"]
        lines = [
            f"### {title}",
            "",
            f"- business_summary: {diagnostic['summary']}",
            f"- recommended_action: {diagnostic['action']}",
            f"- performance_status: `{performance['status']}`",
        ]

        if performance["findings"]:
            for finding in performance["findings"]:
                lines.append(
                    f"- performance_finding: metric=`{finding['metric']}` "
                    f"delta=`{finding['delta']:.6f}` severity=`{finding['severity']}`"
                )
        else:
            lines.append("- performance_finding: none")

        lines.append(f"- drift_status: `{drift['status']}`")
        if drift["status"] == "skipped":
            lines.append(f"- drift_reason: `{drift['reason']}`")
            lines.append("")
            return lines

        lines.append(f"- drift_max_psi: `{drift['max_psi']:.6f}`")
        if drift["top_drift_features"]:
            for item in drift["top_drift_features"]:
                lines.append(f"- top_drift_feature: `{item['feature']}` psi=`{item['psi']:.6f}`")
        else:
            lines.append("- top_drift_feature: none")

        lines.append("")
        return lines

    def build_deviant_change_lines(dataset_name: str, column_name: str, column_summary: dict[str, Any]) -> list[str]:
        if "before_missing_rate" in column_summary:
            return [
                "- deviant_change: "
                f"dataset=`{dataset_name}` column=`{column_name}` "
                f"missing_before=`{column_summary['before_missing_rate']:.4f}` "
                f"missing_after=`{column_summary['after_missing_rate']:.4f}`"
            ]

        return [
            "- deviant_change: "
            f"dataset=`{dataset_name}` column=`{column_name}` "
            f"strategy=`{column_summary['strategy']}` "
            f"fraction=`{column_summary['configured_fraction']:.4f}` "
            f"replacement_value=`{column_summary['replacement_value']}` "
            f"mean_before=`{column_summary['before_mean']:.4f}` "
            f"mean_after=`{column_summary['after_mean']:.4f}`"
        ]

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    deviant_mode_label = "enabled" if deviant_data_summary["enabled"] else "disabled"
    report_lines = [
        "# Pipeline Monitoring Data Models Report",
        "",
        f"- Generated at: `{generated_at}`",
        f"- Run directory: `{run_dir.as_posix()}`",
        f"- Raw NHANES CSV: `{raw_csv_path.as_posix()}`",
        f"- Basic parquet: `{basic_path.as_posix()}`",
        f"- Bio parquet: `{bio_path.as_posix()}`",
        "",
        "## Monitoring",
        "",
        f"- deviant_data_mode: `{deviant_mode_label}`",
    ]
    if deviant_data_summary["enabled"]:
        for dataset_name, dataset_changes in deviant_data_summary["applied_changes"].items():
            for column_name, column_summary in dataset_changes.items():
                report_lines.extend(build_deviant_change_lines(dataset_name, column_name, column_summary))
    report_lines.extend([
        "",
        *build_monitoring_lines("nhanes_basic", monitoring_results["basic"]),
        *build_monitoring_lines("nhanes_bio", monitoring_results["bio"]),
        "## nhanes_basic",
        "",
        *(f"- {key}: {value}" for key, value in basic_eval["metrics"].items()),
        "",
        "```text",
        basic_eval["classification_report"],
        "```",
        "",
        f"- confusion_matrix: `{json.dumps(basic_eval['confusion_matrix'])}`",
        "",
        *build_comparison_lines("nhanes_basic", basic_eval),
        "## nhanes_bio",
        "",
        *(f"- {key}: {value}" for key, value in bio_eval["metrics"].items()),
        "",
        "```text",
        bio_eval["classification_report"],
        "```",
        "",
        f"- confusion_matrix: `{json.dumps(bio_eval['confusion_matrix'])}`",
        "",
        *build_comparison_lines("nhanes_bio", bio_eval),
    ])
    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return report_path


def write_summary_json(
    run_dir: Path,
    raw_csv_path: Path,
    basic_path: Path,
    bio_path: Path,
    preprocessing_preview_path: Path,
    basic_model_dir: Path,
    bio_model_dir: Path,
    basic_eval: dict[str, Any],
    bio_eval: dict[str, Any],
    monitoring_results: dict[str, dict[str, Any]],
    deviant_data_summary: dict[str, Any],
) -> Path:
    '''
        Génère un rapport d'exécution au format json avec les résultats du run et les analyses de dérive
        et de performances.
        Ce format permettra d'automatiser des traitements de runs, par exemple pour faire de l'alerting 
        automatisé
    '''
    summary = {
        "run_dir": run_dir.as_posix(),
        "raw_csv_path": raw_csv_path.as_posix(),
        "basic_parquet_path": basic_path.as_posix(),
        "bio_parquet_path": bio_path.as_posix(),
        "preprocessing_preview_path": preprocessing_preview_path.as_posix(),
        "basic_model_artifacts_dir": basic_model_dir.as_posix(),
        "bio_model_artifacts_dir": bio_model_dir.as_posix(),
        "basic_metrics": basic_eval["metrics"],
        "basic_reference_run_name": basic_eval["reference_run_name"],
        "basic_reference_run_id": basic_eval["reference_run_id"],
        "basic_evaluation_scope": basic_eval["evaluation_scope"],
        "basic_reference_metrics": basic_eval["reference_metrics"],
        "basic_comparison": basic_eval["comparison"],
        "basic_monitoring": monitoring_results["basic"],
        "bio_metrics": bio_eval["metrics"],
        "bio_reference_run_name": bio_eval["reference_run_name"],
        "bio_reference_run_id": bio_eval["reference_run_id"],
        "bio_evaluation_scope": bio_eval["evaluation_scope"],
        "bio_reference_metrics": bio_eval["reference_metrics"],
        "bio_comparison": bio_eval["comparison"],
        "bio_monitoring": monitoring_results["bio"],
        "deviant_data": deviant_data_summary,
        "generated_at": datetime.now().isoformat(),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return summary_path

# endregion


#region Main

def main() -> None:
    args = parse_pipeline_arguments()
    run_dir = make_run_dir()
    print(f"[INFO] Run directory: {run_dir}")

    dataset_artifacts = prepare_datasets_for_run(run_dir, deviant_data=args.deviant_data)
    raw_csv_path = dataset_artifacts["raw_csv_path"]
    basic_split = dataset_artifacts["basic_split"]
    bio_split = dataset_artifacts["bio_split"]
    basic_path = dataset_artifacts["basic_path"]
    bio_path = dataset_artifacts["bio_path"]
    preprocessing_preview_path = dataset_artifacts["preprocessing_preview_path"]
    deviant_data_summary = dataset_artifacts["deviant_data_summary"]

    print(f"[OK] Built processed datasets: {basic_path}, {bio_path}")
    print(f"[OK] Preprocessing preview written to: {preprocessing_preview_path}")
    print(f"[INFO] Deviant data mode: {'enabled' if deviant_data_summary['enabled'] else 'disabled'}")

    client = get_mlflow_client()
    model_bundles = load_reference_model_bundles(client)
    for bundle in model_bundles.values():
        bundle["model"] = force_single_thread_inference(bundle["model"])
    evaluations = evaluate_reference_models_on_current_datasets(model_bundles, basic_split, bio_split)
    monitoring_results = build_monitoring_results(dataset_artifacts, evaluations)
    monitoring_results = enrich_monitoring_with_diagnostic(monitoring_results)
    basic_eval = evaluations["basic"]
    bio_eval = evaluations["bio"]
    basic_model_dir = model_bundles["basic"]["model_artifacts_dir"]
    bio_model_dir = model_bundles["bio"]["model_artifacts_dir"]

    report_path = write_report(
        run_dir,
        raw_csv_path,
        basic_path,
        bio_path,
        basic_eval,
        bio_eval,
        monitoring_results,
        deviant_data_summary,
    )
    summary_path = write_summary_json(
        run_dir,
        raw_csv_path,
        basic_path,
        bio_path,
        preprocessing_preview_path,
        basic_model_dir,
        bio_model_dir,
        basic_eval,
        bio_eval,
        monitoring_results,
        deviant_data_summary,
    )
    print(f"[OK] Report written to: {report_path}")
    print(f"[OK] Summary written to: {summary_path}")

    dvc_status = try_run_dvc_add(
        paths=[LATEST_PIPELINE_RAW_DATASET, LATEST_BASIC_PARQUET, LATEST_BIO_PARQUET],
        run_dir=run_dir,
    )
    print(f"[INFO] DVC status: {dvc_status}")

    log_pipeline_run_to_mlflow(
        run_dir=run_dir,
        raw_csv_path=raw_csv_path,
        basic_path=basic_path,
        bio_path=bio_path,
        preprocessing_preview_path=preprocessing_preview_path,
        basic_eval=basic_eval,
        bio_eval=bio_eval,
        dvc_status=dvc_status,
    )
    print("[OK] Pipeline run logged to MLflow.")


# endregion


if __name__ == "__main__":
    main()



