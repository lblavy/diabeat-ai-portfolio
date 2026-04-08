from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from diabeat_ui.config import MLFLOW_TRACKING_URI, MODEL_SPECS


@dataclass
class ModelBundle:
    model_key: str
    title: str
    experiment_name: str
    experiment_id: str
    run_id: str
    run_name: str
    threshold: float
    model: Any
    preprocessor: Any
    estimator: Any
    feature_names: list[str]
    background_path: Path
    target_col: str
    input_columns: list[str]


# Create the MLflow client bound to the local tracking store.
def get_mlflow_client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)


# Resolve an experiment id from its configured experiment name.
def get_experiment_id_by_name(client: MlflowClient, experiment_name: str) -> str:
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(f"MLflow experiment not found: {experiment_name}")
    return experiment.experiment_id


# Find the latest run matching the configured run name prefix.
def find_latest_run(client: MlflowClient, experiment_name: str, run_name_prefix: str) -> tuple[str, str]:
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

    raise RuntimeError(
        f"No MLflow run found in {experiment_name} with prefix '{run_name_prefix}'."
    )


# Load the packaged sklearn pipeline from one MLflow run.
def load_model_from_run(experiment_id: str, run_id: str) -> tuple[Any, Path]:
    tracking_dir = Path(MLFLOW_TRACKING_URI.replace("file:", ""))
    outputs_dir = tracking_dir / experiment_id / run_id / "outputs"
    model_output_dirs = sorted(
        path for path in outputs_dir.iterdir() if path.is_dir() and path.name.startswith("m-")
    )
    if not model_output_dirs:
        raise RuntimeError(f"No model output directory found for run {run_id}.")

    model_id = model_output_dirs[0].name
    model_artifacts_dir = tracking_dir / experiment_id / "models" / model_id / "artifacts"
    if not model_artifacts_dir.exists():
        raise RuntimeError(f"MLflow model artifacts not found: {model_artifacts_dir}")

    model_uri = f"file:{model_artifacts_dir.as_posix()}"
    model = mlflow.sklearn.load_model(model_uri)
    return model, model_artifacts_dir


# Read the custom decision threshold stored in the run params.
def get_threshold_for_run(client: MlflowClient, run_id: str) -> float:
    run = client.get_run(run_id)
    threshold_raw = run.data.params.get("threshold")
    if threshold_raw is None:
        return 0.5
    try:
        return float(threshold_raw)
    except ValueError:
        return 0.5


# Read the human-friendly run name stored in MLflow tags.
def get_run_name(client: MlflowClient, run_id: str) -> str:
    run = client.get_run(run_id)
    return run.data.tags.get("mlflow.runName", run_id)


# Reduce estimator parallelism to keep local inference predictable.
def force_single_thread_inference(model: Any) -> Any:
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


# Extract the transformed feature names exposed by the preprocessor.
def extract_feature_names(preprocessor: Any) -> list[str]:
    if hasattr(preprocessor, "named_steps") and "column_transformer" in preprocessor.named_steps:
        column_transformer = preprocessor.named_steps["column_transformer"]
        return list(column_transformer.get_feature_names_out())
    if hasattr(preprocessor, "get_feature_names_out"):
        return list(preprocessor.get_feature_names_out())
    raise RuntimeError("Impossible de recuperer les noms de features du preprocessor.")


# Assemble one fully loaded model bundle from the project configuration.
def load_model_bundle(client: MlflowClient, model_key: str) -> ModelBundle:
    spec = MODEL_SPECS[model_key]
    experiment_id, run_id = find_latest_run(
        client=client,
        experiment_name=spec["experiment_name"],
        run_name_prefix=spec["run_name_prefix"],
    )
    model, _ = load_model_from_run(experiment_id=experiment_id, run_id=run_id)
    model = force_single_thread_inference(model)

    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    return ModelBundle(
        model_key=model_key,
        title=spec["title"],
        experiment_name=spec["experiment_name"],
        experiment_id=experiment_id,
        run_id=run_id,
        run_name=get_run_name(client, run_id),
        threshold=get_threshold_for_run(client, run_id),
        model=model,
        preprocessor=preprocessor,
        estimator=estimator,
        feature_names=extract_feature_names(preprocessor),
        background_path=Path(spec["background_path"]),
        target_col=spec["target_col"],
        input_columns=list(spec["input_columns"]),
    )


# Load both application models eagerly for the inference service.
def load_all_model_bundles() -> dict[str, ModelBundle]:
    client = get_mlflow_client()
    return {
        "basic": load_model_bundle(client, "basic"),
        "bio": load_model_bundle(client, "bio"),
    }
