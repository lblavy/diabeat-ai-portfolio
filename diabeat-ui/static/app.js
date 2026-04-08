const API_KEY = "diabeat-demo-token-2026";
const SUPPORT_NOTE = "Ce résultat constitue un signal d’aide à l’appréciation du dossier. Il ne constitue pas une décision médicale.";
const DEFAULT_CTA_LABEL = "Lancer l’analyse";
const LOADING_CTA_LABEL = "Analyse en cours...";

const LEGAL_CONTENT = {
  "authorized-use": {
    kicker: "Cadre d’usage",
    title: "Usages autorisés et interdits",
    body: `
      <p>Cette interface fournit une aide à l’appréciation clinique. Elle ne remplace ni l’examen médical, ni l’interprétation du dossier, ni la décision du professionnel de santé.</p>
      <ul>
        <li>Autorisé : appuyer l’analyse d’un dossier dans un cadre professionnel encadré.</li>
        <li>Non autorisé : poser un diagnostic autonome, automatiser une décision médicale ou se substituer à l’évaluation clinique.</li>
      </ul>
    `,
  },
  privacy: {
    kicker: "Données et confidentialité",
    title: "Données et confidentialité",
    body: `
      <p>Ne pas saisir de nom, prénom, identifiant patient, date de naissance complète, numéro de dossier ou toute autre donnée directement identifiante.</p>
      <p>Cette démonstration est prévue pour des données patient pseudonymisées ou non identifiantes. L’évaluation clinique doit rester conduite dans le respect des règles de confidentialité applicables à votre contexte.</p>
    `,
  },
  "partial-analysis": {
    kicker: "Lecture des résultats",
    title: "Analyse partielle",
    body: `
      <p>Lorsque les biomarqueurs ne sont pas renseignés, la restitution repose uniquement sur l’analyse clinique de base. Le résultat doit alors être interprété comme une lecture partielle.</p>
      <p>L’absence d’analyse biologique complémentaire limite la portée de la restitution et doit être prise en compte dans l’appréciation du dossier.</p>
    `,
  },
  "medical-supervision": {
    kicker: "Supervision humaine",
    title: "Supervision médicale",
    body: `
        <p>L’évaluation médicale prévaut en toutes circonstances, y compris lorsque les indications affichées, les données biologiques, le contexte clinique ou l’examen du patient semblent diverger.</p>
        <p>La restitution fournie par l’assistant ne doit jamais être utilisée seule pour statuer sur une situation clinique.</p>
    `,
  },
};

const form = document.getElementById("prediction-form");
const resultPanel = document.getElementById("result-panel");
const formError = document.getElementById("form-error");
const submitButton = document.getElementById("submit-button");
const modal = document.getElementById("legal-modal");
const modalCloseButton = document.getElementById("modal-close");
const modalKicker = document.getElementById("modal-kicker");
const modalTitle = document.getElementById("modal-title");
const modalBody = document.getElementById("modal-body");

const FIELD_LABELS = {
  age: "Âge",
  bmi: "IMC",
  blood_pressure_systolic: "Pression systolique",
  blood_pressure_diastolic: "Pression diastolique",
  cholesterol: "Cholestérol",
  glucose_level: "Glucose",
  hba1c: "HbA1c",
  triglycerides: "Triglycérides",
  gender: "Sexe",
  family_history: "Antécédents familiaux",
  smoker: "Tabac",
  physical_activity_level: "Activité physique régulière",
};

// Show a visible validation or API error above the form.
function showFormError(message) {
  formError.textContent = message;
  formError.classList.remove("hidden");
}

// Clear the form error area before a new submission attempt.
function clearFormError() {
  formError.textContent = "";
  formError.classList.add("hidden");
}

// Toggle the CTA state while the API call is running.
function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  submitButton.textContent = isLoading ? LOADING_CTA_LABEL : DEFAULT_CTA_LABEL;
}

// Parse one optional numeric field and preserve null when empty.
function parseNumber(value) {
  if (value === "") {
    return null;
  }
  return Number(value);
}

// Build the API payload directly from the submitted form values.
function buildPayload(formData) {
  const payload = {
    age: Number(formData.get("age")),
    gender: formData.get("gender"),
    bmi: Number(formData.get("bmi")),
    blood_pressure_systolic: Number(formData.get("blood_pressure_systolic")),
    blood_pressure_diastolic: Number(formData.get("blood_pressure_diastolic")),
    cholesterol: Number(formData.get("cholesterol")),
    family_history: formData.get("family_history"),
    smoker: formData.get("smoker"),
    physical_activity_level: formData.get("physical_activity_level"),
  };

  const glucoseLevel = parseNumber(formData.get("glucose_level"));
  const hba1c = parseNumber(formData.get("hba1c"));
  const triglycerides = parseNumber(formData.get("triglycerides"));

  if (glucoseLevel !== null) {
    payload.glucose_level = glucoseLevel;
  }
  if (hba1c !== null) {
    payload.hba1c = hba1c;
  }
  if (triglycerides !== null) {
    payload.triglycerides = triglycerides;
  }

  return payload;
}

// Validate the payload before sending it to the API.
function validatePayload(payload) {
  const biomarkerKeys = ["glucose_level", "hba1c", "triglycerides"];
  const providedBiomarkers = biomarkerKeys.filter((key) => payload[key] !== undefined);

  if (providedBiomarkers.length !== 0 && providedBiomarkers.length !== 3) {
    return "Renseigne soit les trois biomarqueurs, soit aucun.";
  }

  const numericKeys = [
    "age",
    "bmi",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "cholesterol",
    ...providedBiomarkers,
  ];

  for (const key of numericKeys) {
    if (!Number.isFinite(payload[key])) {
      return `Valeur numérique invalide pour ${FIELD_LABELS[key]}.`;
    }
  }

  return null;
}

// Translate backend validation messages into clinician-facing French text.
function translateValidationMessage(fieldName, message) {
  const label = FIELD_LABELS[fieldName] || fieldName;

  if (message.includes("less than or equal to")) {
    const limit = message.split("less than or equal to ")[1];
    return `Valeur invalide pour ${label} : doit être inférieure ou égale à ${limit}.`;
  }
  if (message.includes("greater than or equal to")) {
    const limit = message.split("greater than or equal to ")[1];
    return `Valeur invalide pour ${label} : doit être supérieure ou égale à ${limit}.`;
  }
  if (message.includes("Input should be a valid number")) {
    return `Valeur invalide pour ${label} : un nombre est attendu.`;
  }
  return `Valeur invalide pour ${label} : ${message}`;
}

// Normalize API error payloads into one readable message.
function formatApiError(errorBody) {
  if (Array.isArray(errorBody.detail)) {
    return errorBody.detail.map((item) => {
      const fieldName = item.loc && item.loc.length >= 3 ? item.loc[2] : null;
      if (fieldName) {
        return translateValidationMessage(fieldName, item.msg);
      }
      return item.msg;
    }).join(" ");
  }
  if (typeof errorBody.detail === "string") {
    return errorBody.detail;
  }
  return "Erreur lors de l'appel à l'API.";
}

// Map one model result to its visual badge and card state.
function getVisualState(modelResult) {
  if (modelResult.status === "not_run") {
    return {
      badge: "Non réalisée",
      className: "not-run",
    };
  }
  if (modelResult.signal_level === "attention") {
    return {
      badge: "⚠️ Vigilance",
      className: "attention",
    };
  }
  return {
    badge: "Indication faible",
    className: "neutral",
  };
}

// Derive the global vigilance banner from the two model outputs.
function getVigilanceState(data) {
  const hasAttention = [data.basic, data.bio].some(
    (item) => item.status === "available" && item.signal_level === "attention"
  );

  if (hasAttention) {
    return {
      badge: "⚠️ Vigilance",
      title: "Signal à apprécier cliniquement",
      level: "ÉLEVÉ",
      className: "high",
    };
  }

  if (data.bio.status === "not_run") {
    return {
      badge: "📋 Lecture partielle",
      title: "Analyse clinique à contextualiser",
      level: "MODÉRÉ",
      className: "moderate",
    };
  }

  return {
    badge: "📋 Indication faible",
    title: "Pas de signal marqué",
    level: "FAIBLE",
    className: "low",
  };
}

// Apply one visual variant class to a result element.
function applyClassVariant(element, baseClass, variant) {
  element.className = `${baseClass} ${baseClass}-${variant}`;
}

// Render the bullet list of key contributors for one model card.
function renderContributors(elementId, contributors, modelResult) {
  const list = document.getElementById(elementId);
  list.innerHTML = "";

  if (modelResult.status === "not_run") {
    const item = document.createElement("li");
    item.textContent = "Analyse biologique non réalisée : biomarqueurs non renseignés.";
    list.appendChild(item);
    return;
  }

  if (!contributors || contributors.length === 0) {
    const item = document.createElement("li");
    item.textContent = "Aucun facteur dominant mis en avant dans cette lecture.";
    list.appendChild(item);
    return;
  }

  for (const contributor of contributors) {
    const item = document.createElement("li");
    item.innerHTML = `<strong>${contributor.label}</strong> → ${contributor.detail}`;
    list.appendChild(item);
  }
}

// Fill one result card with its title, summary, badge and contributors.
function renderModel(prefix, modelResult) {
  const visualState = getVisualState(modelResult);
  document.getElementById(`${prefix}-title`).textContent = modelResult.title;
  document.getElementById(`${prefix}-summary`).textContent = modelResult.summary;
  document.getElementById(`${prefix}-badge`).textContent = visualState.badge;
  applyClassVariant(document.getElementById(`${prefix}-badge`), "result-badge", visualState.className);
  applyClassVariant(document.getElementById(`${prefix}-card`), "result-card", visualState.className);
  renderContributors(`${prefix}-contributors`, modelResult.contributors || [], modelResult);
}

// Fill the top banner that summarizes the overall vigilance level.
function renderGlobalSummary(data) {
  const state = getVigilanceState(data);
  document.getElementById("global-badge").textContent = state.badge;
  document.getElementById("global-title").textContent = state.title;
  document.getElementById("global-level").textContent = state.level;
  document.getElementById("global-summary").textContent = data.global_summary;
  document.querySelector(".support-note").textContent = SUPPORT_NOTE;
  applyClassVariant(document.getElementById("global-banner"), "summary-hero", state.className);
  applyClassVariant(document.getElementById("global-badge"), "summary-badge", state.className);
  applyClassVariant(document.getElementById("global-level"), "vigilance-level", state.className);
}

// Open one legal-information modal from its configured content key.
function openModal(key) {
  const content = LEGAL_CONTENT[key];
  if (!content) {
    return;
  }

  modalKicker.textContent = content.kicker;
  modalTitle.textContent = content.title;
  modalBody.innerHTML = content.body;
  modal.classList.remove("hidden");
  modal.setAttribute("aria-hidden", "false");
  document.body.classList.add("modal-open");
}

// Close the currently opened legal-information modal.
function closeModal() {
  modal.classList.add("hidden");
  modal.setAttribute("aria-hidden", "true");
  document.body.classList.remove("modal-open");
}

// Bind modal open and close interactions once at page load.
function initLegalModal() {
  document.querySelectorAll("[data-modal]").forEach((button) => {
    button.addEventListener("click", () => openModal(button.dataset.modal));
  });

  document.querySelectorAll("[data-close-modal]").forEach((element) => {
    element.addEventListener("click", closeModal);
  });

  modalCloseButton.addEventListener("click", closeModal);

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !modal.classList.contains("hidden")) {
      closeModal();
    }
  });
}

initLegalModal();

// Submit the form to the API and refresh the UI with the returned analysis.
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearFormError();

  const payload = buildPayload(new FormData(form));
  const validationMessage = validatePayload(payload);
  if (validationMessage) {
    showFormError(validationMessage);
    return;
  }

  setLoading(true);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": API_KEY,
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errorBody = await response.json();
      showFormError(formatApiError(errorBody));
      return;
    }

    const data = await response.json();
    renderGlobalSummary(data);
    document.getElementById("disclaimer").textContent = data.disclaimer;

    renderModel("basic", data.basic);
    renderModel("bio", data.bio);

    resultPanel.classList.remove("hidden");
    resultPanel.classList.remove("is-visible");
    void resultPanel.offsetWidth;
    resultPanel.classList.add("is-visible");
    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showFormError("Impossible de lancer l’analyse pour le moment.");
  } finally {
    setLoading(false);
  }
});
