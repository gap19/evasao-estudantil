"use strict";

/* --------------------------------------------------------------------------
   Configuração
   -------------------------------------------------------------------------- */

// Endereço do back-end em execução local
const API_URL = "http://127.0.0.1:5000";

// Maior valor absoluto da função de decisão representado no eixo do resultado
const SCORE_AXIS_LIMIT = 8;

// Perfis de exemplo para demonstração
const EXAMPLES = {
  a: {
    age_at_enrollment: 19,
    admission_grade: 140,
    previous_qualification_grade: 145,
    scholarship_holder: 1,
    debtor: 0,
    tuition_fees_up_to_date: 1,
    units_enrolled_1st_sem: 6,
    units_evaluations_1st_sem: 7,
    units_approved_1st_sem: 6,
    units_grade_1st_sem: 13.5,
  },
  b: {
    age_at_enrollment: 27,
    admission_grade: 118,
    previous_qualification_grade: 120,
    scholarship_holder: 0,
    debtor: 1,
    tuition_fees_up_to_date: 0,
    units_enrolled_1st_sem: 6,
    units_evaluations_1st_sem: 8,
    units_approved_1st_sem: 0,
    units_grade_1st_sem: 0,
  },
};

const SUMMARIES = {
  0: "O modelo classifica este perfil como propenso à conclusão do curso.",
  1: "O modelo classifica este perfil como propenso à evasão.",
};

const MESSAGES = {
  apiUnavailable: `API indisponível. Inicie o back-end em ${API_URL}.`,
  rejected: "A API rejeitou os dados informados. Verifique os campos e tente novamente.",
  approvedAboveEnrolled: "As unidades aprovadas não podem exceder as unidades matriculadas.",
  approvedAboveEvaluations: "As unidades aprovadas não podem exceder as avaliações realizadas.",
  gradeWithoutApproval: "A média deve ser zero quando não há unidades aprovadas.",
  approvalBelowMinimum: "Quando há unidades aprovadas, a média deve ser de ao menos 9,5.",
};

const FIELD_LABELS = {
  age_at_enrollment: "Idade na matrícula",
  admission_grade: "Nota de admissão",
  previous_qualification_grade: "Nota da qualificação anterior",
  scholarship_holder: "Bolsista",
  debtor: "Possui dívidas",
  tuition_fees_up_to_date: "Mensalidades em dia",
  units_enrolled_1st_sem: "Unidades matriculadas",
  units_evaluations_1st_sem: "Avaliações realizadas",
  units_approved_1st_sem: "Unidades aprovadas",
  units_grade_1st_sem: "Média das notas",
};

/* --------------------------------------------------------------------------
   Elementos da página
   -------------------------------------------------------------------------- */

const form = document.getElementById("student-form");
const submitButton = document.getElementById("submit-button");
const modelStatus = document.getElementById("model-status");
const modelData = document.getElementById("model-data");

const result = document.getElementById("result");
const resultPlaceholder = document.getElementById("result-placeholder");
const resultContent = document.getElementById("result-content");
const resultLabel = document.getElementById("result-label");
const resultSummary = document.getElementById("result-summary");
const resultStale = document.getElementById("result-stale");
const resultError = document.getElementById("result-error");
const scoreAxis = document.getElementById("score-axis");
const scoreMarker = document.getElementById("score-marker");
const scoreCaption = document.getElementById("score-caption");
const scoreFactors = document.getElementById("score-factors");
const factorsList = document.getElementById("factors-list");

/* --------------------------------------------------------------------------
   Formatação
   -------------------------------------------------------------------------- */

const integerFormat = new Intl.NumberFormat("pt-BR");
const decimalFormat = new Intl.NumberFormat("pt-BR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
const signedFormat = new Intl.NumberFormat("pt-BR", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  signDisplay: "always",
});

/* --------------------------------------------------------------------------
   Ficha do modelo
   -------------------------------------------------------------------------- */

/** Consulta a rota /model e preenche a ficha do modelo no cabeçalho. */
async function loadModelInfo() {
  try {
    const response = await fetch(`${API_URL}/model`);
    if (!response.ok) {
      throw new Error(`Resposta inesperada: ${response.status}`);
    }
    renderModelInfo(await response.json());
  } catch (error) {
    modelStatus.textContent = MESSAGES.apiUnavailable;
    modelStatus.classList.add("is-error");
  }
}

function renderModelInfo(info) {
  const values = {
    model_name: info.model_name,
    training_rows: `n = ${integerFormat.format(info.training_rows)}`,
    holdout_rows: `n = ${integerFormat.format(info.holdout_rows)}`,
    accuracy: decimalFormat.format(info.holdout_metrics.accuracy),
    precision: decimalFormat.format(info.holdout_metrics.precision),
    recall: decimalFormat.format(info.holdout_metrics.recall),
    f1: decimalFormat.format(info.holdout_metrics.f1),
  };
  modelData.querySelectorAll("[data-model]").forEach((cell) => {
    cell.textContent = values[cell.dataset.model];
  });
  modelStatus.hidden = true;
  modelData.hidden = false;
}

/* --------------------------------------------------------------------------
   Formulário
   -------------------------------------------------------------------------- */

/** Lê o formulário e devolve os valores convertidos em números. */
function readForm() {
  const student = {};
  new FormData(form).forEach((value, name) => {
    student[name] = Number(value);
  });
  return student;
}

/** Preenche o formulário com um dos perfis de exemplo. */
function fillForm(student) {
  Object.entries(student).forEach(([name, value]) => {
    const field = form.elements[name];
    if (field instanceof RadioNodeList) {
      field.value = String(value);
    } else {
      field.value = value;
    }
  });
  validateConsistency();
  resultError.hidden = true;
  if (resultContent.hidden) {
    resultPlaceholder.hidden = false;
  }
  markResultAsStale();
}

/**
 * Verifica as regras de consistência entre os campos do primeiro semestre e
 * registra as mensagens na validação nativa do navegador.
 */
function validateConsistency() {
  const { units_enrolled_1st_sem, units_evaluations_1st_sem, units_approved_1st_sem, units_grade_1st_sem } =
    form.elements;
  const enrolled = units_enrolled_1st_sem.valueAsNumber;
  const evaluations = units_evaluations_1st_sem.valueAsNumber;
  const approved = units_approved_1st_sem.valueAsNumber;
  const grade = units_grade_1st_sem.valueAsNumber;

  let approvedMessage = "";
  if (approved > enrolled) {
    approvedMessage = MESSAGES.approvedAboveEnrolled;
  } else if (approved > evaluations) {
    approvedMessage = MESSAGES.approvedAboveEvaluations;
  }

  let gradeMessage = "";
  if (approved === 0 && grade > 0) {
    gradeMessage = MESSAGES.gradeWithoutApproval;
  } else if (approved > 0 && grade < 9.5) {
    gradeMessage = MESSAGES.approvalBelowMinimum;
  }

  units_approved_1st_sem.setCustomValidity(approvedMessage);
  units_grade_1st_sem.setCustomValidity(gradeMessage);
}

/* --------------------------------------------------------------------------
   Predição
   -------------------------------------------------------------------------- */

/** Envia os dados do estudante à API e devolve a predição. */
async function requestPrediction(student) {
  let response;
  try {
    response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(student),
    });
  } catch (error) {
    throw new Error(MESSAGES.apiUnavailable);
  }

  if (response.status === 422) {
    throw new Error(describeValidationErrors(await response.json()));
  }
  if (!response.ok) {
    throw new Error(`A API respondeu com o código ${response.status}.`);
  }
  return response.json();
}

/**
 * Converte os erros de validação da API em uma mensagem legível. As regras de
 * consistência entre campos já vêm descritas em português pela API.
 */
function describeValidationErrors(errors) {
  if (!Array.isArray(errors) || errors.length === 0) {
    return MESSAGES.rejected;
  }
  const consistencyError = errors.find((error) => Array.isArray(error.loc) && error.loc.length === 0);
  if (consistencyError) {
    return consistencyError.msg;
  }
  const fieldName = Array.isArray(errors[0].loc) ? errors[0].loc[0] : null;
  if (fieldName && FIELD_LABELS[fieldName]) {
    return `Valor inválido em "${FIELD_LABELS[fieldName]}". Verifique a faixa indicada no formulário.`;
  }
  return MESSAGES.rejected;
}

function renderPrediction({ prediction, label, decision_score: score, top_factors: factors = [] }) {
  result.dataset.class = prediction;
  result.classList.remove("is-stale");
  resultLabel.textContent = label;
  resultSummary.textContent = SUMMARIES[prediction];
  renderScoreAxis(score);
  renderFactors(factors);

  resultStale.hidden = true;
  resultError.hidden = true;
  resultPlaceholder.hidden = true;
  resultContent.hidden = false;
}

/** Posiciona o marcador no eixo conforme o valor da função de decisão. */
function renderScoreAxis(score) {
  scoreAxis.hidden = score == null;
  if (score == null) {
    return;
  }
  const clamped = Math.max(-SCORE_AXIS_LIMIT, Math.min(SCORE_AXIS_LIMIT, score));
  const position = ((clamped + SCORE_AXIS_LIMIT) / (2 * SCORE_AXIS_LIMIT)) * 100;
  scoreMarker.style.left = `${position}%`;
  scoreCaption.textContent =
    `Função de decisão: ${signedFormat.format(score)}. O zero é a fronteira entre as classes; ` +
    "na faixa de -1 a +1, a margem do classificador, a predição é menos segura.";
}

/** Lista os atributos que mais deslocaram o escore em relação ao perfil médio. */
function renderFactors(factors) {
  factorsList.replaceChildren();
  if (!Array.isArray(factors) || factors.length === 0) {
    scoreFactors.hidden = true;
    return;
  }
  factors.forEach(({ label, contribution, direction }) => {
    const item = document.createElement("li");
    item.className = "factors__item";

    const name = document.createElement("span");
    name.textContent = label;

    const delta = document.createElement("span");
    delta.className = `factors__delta factors__delta--${direction}`;
    const targetLabel = direction === "dropout" ? "Evasão" : "Conclusão";
    delta.textContent = `${signedFormat.format(contribution)} (${targetLabel})`;

    item.append(name, delta);
    factorsList.appendChild(item);
  });
  scoreFactors.hidden = false;
}

function renderError(message) {
  delete result.dataset.class;
  result.classList.remove("is-stale");
  resultContent.hidden = true;
  resultPlaceholder.hidden = true;
  resultStale.hidden = true;
  resultError.textContent = message;
  resultError.hidden = false;
}

/** Sinaliza que o resultado exibido não corresponde mais aos dados do formulário. */
function markResultAsStale() {
  if (resultContent.hidden) {
    return;
  }
  result.classList.add("is-stale");
  resultStale.hidden = false;
}

function clearResult() {
  form.elements.units_approved_1st_sem.setCustomValidity("");
  form.elements.units_grade_1st_sem.setCustomValidity("");
  delete result.dataset.class;
  result.classList.remove("is-stale");
  factorsList.replaceChildren();
  scoreFactors.hidden = true;
  resultStale.hidden = true;
  resultContent.hidden = true;
  resultError.hidden = true;
  resultPlaceholder.hidden = false;
}

async function handleSubmit(event) {
  event.preventDefault();
  validateConsistency();
  if (!form.reportValidity()) {
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = "Calculando…";
  try {
    renderPrediction(await requestPrediction(readForm()));
    // Em telas estreitas, o resultado fica abaixo do formulário
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    renderError(error.message);
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Calcular predição";
  }
}

/* --------------------------------------------------------------------------
   Eventos
   -------------------------------------------------------------------------- */

form.addEventListener("submit", handleSubmit);
form.addEventListener("reset", clearResult);
form.addEventListener("input", () => {
  validateConsistency();
  resultError.hidden = true;
  if (resultContent.hidden) {
    resultPlaceholder.hidden = false;
  }
  markResultAsStale();
});

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => fillForm(EXAMPLES[button.dataset.example]));
});

loadModelInfo();
