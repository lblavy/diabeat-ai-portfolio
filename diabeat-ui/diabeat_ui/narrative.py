from __future__ import annotations

from diabeat_ui.config import DISCLAIMER_TEXT
from diabeat_ui.schemas import ModelInterpretation


# Return the interpretation text aligned with each model's intended role.
def build_model_summary(model_key: str, positive_signal: bool) -> tuple[str, str]:
    if model_key == "basic" and positive_signal:
        return (
            "attention",
            "Le profil clinique de base contient plusieurs éléments allant dans le sens d'un profil à risque de diabète ou d'un état de prédiabète. "
            "Ce résultat doit être compris comme une aide à la vigilance, et non comme une conclusion clinique.",
        )
    if model_key == "basic":
        return (
            "no_strong_signal",
            "Le profil clinique de base ne met pas en évidence de signal marqué. "
            "Ce résultat ne suffit pas à écarter un risque et doit rester secondaire par rapport au contexte clinique.",
        )

    if positive_signal:
        return (
            "attention",
            "Les biomarqueurs saisis vont dans le sens d'un profil biologique compatible avec un diabète déjà établi ou fortement évocateur sur le plan glycémique. "
            "Ce signal doit être confronté au contexte clinique et biologique complet.",
        )
    return (
        "no_strong_signal",
        "Les biomarqueurs saisis ne mettent pas en évidence de signal biologique marqué en faveur d'un diabète déjà établi. "
        "Ce résultat ne remplace pas une interprétation médicale.",
    )


# Build the placeholder interpretation when biology is not available.
def build_bio_not_run_interpretation() -> ModelInterpretation:
    return ModelInterpretation(
        status="not_run",
        signal_level="not_applicable",
        title="Analyse des biomarqueurs",
        summary=(
            "L'analyse des biomarqueurs n'a pas été lancée, car les trois biomarqueurs requis "
            "(glucose, HbA1c, triglycérides) n'ont pas été fournis."
        ),
        contributors=[],
        not_run_reason="biomarkers_missing",
    )


# Build the joint synthesis that reconciles early-risk and biomarker signals.
def build_global_summary(
    basic_positive_signal: bool,
    bio_positive_signal: bool | None,
) -> str:
    if bio_positive_signal is None:
        if basic_positive_signal:
            return (
                "Le profil clinique de base suggère un besoin de vigilance, mais aucun biomarqueur exploitable n'a été fourni "
                "pour compléter l'analyse."
            )
        return (
            "Le profil clinique de base ne montre pas de signal marqué. Aucun biomarqueur exploitable n'a été fourni "
            "pour compléter l'analyse."
        )

    if basic_positive_signal and bio_positive_signal:
        return (
            "Les deux analyses vont dans le sens d'un signal de vigilance. Ce résultat constitue une aide à "
            "l'appréciation du dossier, et non une décision automatisée."
        )
    if basic_positive_signal and not bio_positive_signal:
        return (
            "Le profil clinique de base appelle à la vigilance, mais les biomarqueurs saisis ne vont pas dans le même sens. "
            "Dans ce cas, il convient de privilégier une lecture prudente et contextualisée."
        )
    if not basic_positive_signal and bio_positive_signal:
        return (
            "Le profil clinique de base est peu contributif, mais les biomarqueurs saisis vont dans le sens d'un signal "
            "biologique plus robuste. Dans ce cas, l'analyse des biomarqueurs mérite d'être regardée en priorité."
        )
    return (
        "Les analyses disponibles ne mettent pas en évidence de signal marqué. Une interprétation clinique reste toutefois "
        "nécessaire."
    )


# Return the shared medical disclaimer used by the API and UI.
def get_disclaimer() -> str:
    return DISCLAIMER_TEXT
