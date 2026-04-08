from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from diabeat_ui.explainability import ExplainerBundle, build_contributors, build_explainer
from diabeat_ui.input_adapter import has_biomarkers, to_basic_dataframe, to_bio_dataframe
from diabeat_ui.mlflow_loader import ModelBundle, load_all_model_bundles
from diabeat_ui.narrative import (
    build_bio_not_run_interpretation,
    build_global_summary,
    build_model_summary,
    get_disclaimer,
)
from diabeat_ui.schemas import ModelInterpretation, PatientInferenceInput, PredictionResponse


@dataclass
class ModelRuntime:
    bundle: ModelBundle
    explainer: ExplainerBundle


class InferenceService:
    # Load both model runtimes once when the service starts.
    def __init__(self) -> None:
        bundles = load_all_model_bundles()
        self.model_runtimes: dict[str, ModelRuntime] = {
            model_key: ModelRuntime(bundle=bundle, explainer=build_explainer(bundle))
            for model_key, bundle in bundles.items()
        }

    # Run the full inference flow and assemble the final API response.
    def predict(self, payload: PatientInferenceInput) -> PredictionResponse:
        payload_dict = payload.model_dump()

        basic_result, basic_positive_signal = self._run_model(
            model_key="basic",
            input_frame=to_basic_dataframe(payload),
            payload_dict=payload_dict,
        )

        bio_positive_signal: bool | None = None
        if has_biomarkers(payload):
            bio_result, bio_positive_signal = self._run_model(
                model_key="bio",
                input_frame=to_bio_dataframe(payload),
                payload_dict=payload_dict,
            )
        else:
            bio_result = build_bio_not_run_interpretation()

        return PredictionResponse(
            global_summary=build_global_summary(
                basic_positive_signal=basic_positive_signal,
                bio_positive_signal=bio_positive_signal,
            ),
            basic=basic_result,
            bio=bio_result,
            disclaimer=get_disclaimer(),
        )

    # Execute one model, then build its summary and contributors.
    def _run_model(
        self,
        model_key: str,
        input_frame: Any,
        payload_dict: dict[str, object],
    ) -> tuple[ModelInterpretation, bool]:
        runtime = self.model_runtimes[model_key]
        bundle = runtime.bundle

        score = float(bundle.model.predict_proba(input_frame.loc[:, bundle.input_columns])[:, 1][0])
        positive_signal = score >= bundle.threshold
        signal_level, summary = build_model_summary(model_key=model_key, positive_signal=positive_signal)
        contributors = build_contributors(
            bundle=bundle,
            explainer_bundle=runtime.explainer,
            input_frame=input_frame,
            payload=payload_dict,
        )

        return (
            ModelInterpretation(
                status="available",
                signal_level=signal_level,
                title=bundle.title,
                summary=summary,
                contributors=contributors,
            ),
            positive_signal,
        )
