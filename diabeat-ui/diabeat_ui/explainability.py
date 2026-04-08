from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap

from diabeat_ui.config import BACKGROUND_SAMPLE_SIZE, DEFAULT_EXPLANATION_COUNT
from diabeat_ui.feature_mapping import describe_feature_value, get_feature_label, group_contributions
from diabeat_ui.mlflow_loader import ModelBundle
from diabeat_ui.schemas import ContributorItem

RELATIVE_CONTRIBUTION_CUTOFF = 0.25


@dataclass
class ExplainerBundle:
    explainer: Any


# Convert sparse or backend-specific outputs into a dense numpy array.
def to_dense_array(values: Any) -> np.ndarray:
    if hasattr(values, "toarray"):
        return values.toarray()
    return np.asarray(values)


# Load and trim the background dataset used to initialize SHAP.
# datasets are loaded from the data folder and not from DVC for now
def load_background_frame(bundle: ModelBundle) -> pd.DataFrame:
    if not bundle.background_path.exists():
        raise FileNotFoundError(
            f"Background dataset not found for {bundle.model_key}: {bundle.background_path}"
        )

    background_df = pd.read_parquet(bundle.background_path)
    background_df = background_df.drop(columns=[bundle.target_col, "cycle_end_year"], errors="ignore")
    background_df = background_df.loc[:, bundle.input_columns]
    if len(background_df) > BACKGROUND_SAMPLE_SIZE:
        background_df = background_df.sample(n=BACKGROUND_SAMPLE_SIZE, random_state=42)
    return background_df


# Build the SHAP explainer best suited to the loaded estimator.
def build_explainer(bundle: ModelBundle) -> ExplainerBundle:
    background_df = load_background_frame(bundle)
    background_transformed = to_dense_array(bundle.preprocessor.transform(background_df))

    estimator_name = bundle.estimator.__class__.__name__.lower()
    if "logisticregression" in estimator_name:
        explainer = shap.LinearExplainer(bundle.estimator, background_transformed)
    else:
        explainer = shap.TreeExplainer(bundle.estimator)

    return ExplainerBundle(explainer=explainer)


# Extract SHAP values associated with the positive class only.
def extract_positive_class_shap_values(raw_shap_values: Any) -> np.ndarray:
    if isinstance(raw_shap_values, list):
        if len(raw_shap_values) == 1:
            return np.asarray(raw_shap_values[0])
        return np.asarray(raw_shap_values[1])

    shap_array = np.asarray(raw_shap_values)
    if shap_array.ndim == 3:
        return shap_array[:, :, 1]
    return shap_array


# Keep only the strongest positive contributors for the final explanation.
def select_positive_contributors(
    grouped_contributions: dict[str, float],
    max_items: int,
) -> list[tuple[str, float]]:
    positive_items = [
        (key, value) for key, value in grouped_contributions.items() if value > 0
    ]
    positive_items.sort(key=lambda item: item[1], reverse=True)

    if not positive_items:
        return []

    top_contribution = positive_items[0][1]
    minimum_useful_contribution = top_contribution * RELATIVE_CONTRIBUTION_CUTOFF
    filtered_items = [
        item for item in positive_items if item[1] >= minimum_useful_contribution
    ]

    if not filtered_items:
        filtered_items = positive_items[:1]

    return filtered_items[:max_items]


# Build the UI-ready explanation items from the SHAP output.
def build_contributors(
    bundle: ModelBundle,
    explainer_bundle: ExplainerBundle,
    input_frame: pd.DataFrame,
    payload: dict[str, object],
    max_items: int = DEFAULT_EXPLANATION_COUNT,
) -> list[ContributorItem]:
    transformed_input = to_dense_array(bundle.preprocessor.transform(input_frame.loc[:, bundle.input_columns]))
    raw_shap_values = explainer_bundle.explainer.shap_values(transformed_input)
    positive_class_values = extract_positive_class_shap_values(raw_shap_values)
    grouped_contributions = group_contributions(
        feature_names=bundle.feature_names,
        shap_values=positive_class_values[0].tolist(),
    )

    selected_items = select_positive_contributors(
        grouped_contributions=grouped_contributions,
        max_items=max_items,
    )

    contributors: list[ContributorItem] = []
    for feature_key, _ in selected_items:
        contributors.append(
            ContributorItem(
                label=get_feature_label(feature_key),
                effect="contribue au signal positif",
                detail=describe_feature_value(feature_key, payload),
            )
        )
    return contributors
