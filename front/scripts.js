"use strict";

/* --------------------------------------------------------------------------
   Configuração
   -------------------------------------------------------------------------- */

// Endereço do back-end em execução local
const API_URL = "http://127.0.0.1:5000";

// Tempo máximo de espera por uma resposta da API, em milissegundos
const REQUEST_TIMEOUT_MS = 10000;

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
  modelInfoInvalid: "A API respondeu, mas a ficha do modelo não pôde ser exibida.",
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

// Preferência do sistema por menos animações, respeitada na rolagem até o resultado
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* --------------------------------------------------------------------------
   Elementos do DOM
   -------------------------------------------------------------------------- */

const form = document.getElementById("student-form");
const submitButton = document.getElementById("submit-button");
const submitLabel = submitButton.querySelector(".button__label");
const modelStatus = document.getElementById("model-status");
const modelData = document.getElementById("model-data");
const presetButtons = Array.from(document.querySelectorAll("[data-example]"));

const fieldApproved = document.getElementById("field-approved");
const fieldGrade = document.getElementById("field-grade");
const approvedErrorEl = document.getElementById("units_approved_1st_sem-error");
const gradeErrorEl = document.getElementById("units_grade_1st_sem-error");

const result = document.getElementById("result");
const resultBadge = document.getElementById("result-badge");
const resultPlaceholder = document.getElementById("result-placeholder");
const resultContent = document.getElementById("result-content");
const resultLabel = document.getElementById("result-label");
const resultZone = document.getElementById("result-zone");
const resultSummary = document.getElementById("result-summary");
const resultStale = document.getElementById("result-stale");
const resultError = document.getElementById("result-error");

const scoreAxis = document.getElementById("score-axis");
const scoreValue = document.getElementById("score-value");
const scoreFill = document.getElementById("score-fill");
const scoreMarker = document.getElementById("score-marker");
const scoreCaption = document.getElementById("score-caption");
const scoreFactors = document.getElementById("score-factors");
const factorsList = document.getElementById("factors-list");

/* --------------------------------------------------------------------------
   Estado
   -------------------------------------------------------------------------- */

// Revisão dos dados do formulário: muda a cada edição, preset ou limpeza, o que
// permite descartar respostas que cheguem depois de os dados terem sido alterados
let formRevision = 0;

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

/** Consulta o endpoint /model e preenche a ficha do modelo no cabeçalho. */
async function loadModelInfo() {
  let response;
  try {
    response = await fetch(`${API_URL}/model`, {
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
  } catch (error) {
    showModelStatus(MESSAGES.apiUnavailable);
    return;
  }

  if (!response.ok) {
    showModelStatus(`A API respondeu com o código ${response.status} ao consultar o modelo.`);
    return;
  }
  try {
    renderModelInfo(await response.json());
  } catch (error) {
    showModelStatus(MESSAGES.modelInfoInvalid);
  }
}

function showModelStatus(message) {
  modelStatus.textContent = message;
  modelStatus.classList.add("is-error");
  modelStatus.hidden = false;
  modelData.hidden = true;
}

function renderModelInfo(info) {
  const metrics = info.holdout_metrics;
  const values = {
    model_name: info.model_name,
    training_rows: `n = ${integerFormat.format(info.training_rows)}`,
    holdout_rows: `n = ${integerFormat.format(info.holdout_rows)}`,
    accuracy: decimalFormat.format(metrics.accuracy),
    precision: decimalFormat.format(metrics.precision),
    recall: decimalFormat.format(metrics.recall),
    f1: decimalFormat.format(metrics.f1),
  };

  modelData.querySelectorAll("[data-model]").forEach((cell) => {
    cell.textContent = values[cell.dataset.model];
  });

  modelStatus.classList.remove("is-error");
  modelStatus.hidden = true;
  modelData.hidden = false;

  requestAnimationFrame(() => {
    modelData.querySelectorAll("[data-meter]").forEach((bar) => {
      const ratio = Number(metrics[bar.dataset.meter]) || 0;
      const clamped = Math.max(0, Math.min(1, ratio));
      bar.style.width = `${(clamped * 100).toFixed(1)}%`;
    });
  });
}

/* --------------------------------------------------------------------------
   Formulário
   -------------------------------------------------------------------------- */

/** Lê o formulário e converte os valores em números. */
function readForm() {
  const student = {};
  new FormData(form).forEach((value, name) => {
    student[name] = Number(value);
  });
  return student;
}

function setActivePreset(activeKey) {
  presetButtons.forEach((button) => {
    const isActive = button.dataset.example === activeKey;
    button.setAttribute("aria-pressed", String(isActive));
  });
}

/** Preenche o formulário com um dos presets de referência. */
function fillForm(key) {
  Object.entries(EXAMPLES[key]).forEach(([name, value]) => {
    const field = form.elements[name];
    if (field instanceof RadioNodeList) {
      field.value = String(value);
    } else {
      field.value = value;
    }
  });
  setActivePreset(key);
  handleFormChange();
}

/**
 * Registra uma alteração nos dados do formulário: revalida a consistência entre
 * os campos e marca o resultado exibido como desatualizado ou, se não houver
 * resultado, devolve o painel ao estado inicial.
 */
function handleFormChange() {
  formRevision += 1;
  validateConsistency();
  if (resultContent.hidden) {
    showIdleState();
  } else {
    markResultAsStale();
  }
}

function setFieldFeedback(container, errorEl, input, message) {
  input.setCustomValidity(message);
  container.classList.toggle("is-invalid", Boolean(message));
  // O texto só é regravado quando muda, para que o aviso (role="alert") não seja
  // anunciado novamente a cada alteração feita em outro campo
  if (errorEl.textContent !== message) {
    errorEl.textContent = message;
  }
  errorEl.hidden = !message;
}

/**
 * Verifica a coerência entre os campos do primeiro semestre, atualiza o aviso
 * exibido abaixo do campo e registra a mensagem na validação nativa do navegador.
 */
function validateConsistency() {
  const {
    units_enrolled_1st_sem,
    units_evaluations_1st_sem,
    units_approved_1st_sem,
    units_grade_1st_sem,
  } = form.elements;

  const enrolled = units_enrolled_1st_sem.valueAsNumber;
  const evaluations = units_evaluations_1st_sem.valueAsNumber;
  const approved = units_approved_1st_sem.valueAsNumber;
  const grade = units_grade_1st_sem.valueAsNumber;

  let approvedMessage = "";
  if (!Number.isNaN(approved) && !Number.isNaN(enrolled) && approved > enrolled) {
    approvedMessage = MESSAGES.approvedAboveEnrolled;
  } else if (!Number.isNaN(approved) && !Number.isNaN(evaluations) && approved > evaluations) {
    approvedMessage = MESSAGES.approvedAboveEvaluations;
  }

  let gradeMessage = "";
  if (!Number.isNaN(approved) && !Number.isNaN(grade)) {
    if (approved === 0 && grade > 0) {
      gradeMessage = MESSAGES.gradeWithoutApproval;
    } else if (approved > 0 && grade < 9.5) {
      gradeMessage = MESSAGES.approvalBelowMinimum;
    }
  }

  setFieldFeedback(fieldApproved, approvedErrorEl, units_approved_1st_sem, approvedMessage);
  setFieldFeedback(fieldGrade, gradeErrorEl, units_grade_1st_sem, gradeMessage);
}

/* --------------------------------------------------------------------------
   Predição
   -------------------------------------------------------------------------- */

/** Envia os dados do estudante à API e retorna o resultado da predição. */
async function requestPrediction(student) {
  let response;
  try {
    response = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(student),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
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
 * Converte o payload de erro de validação da API em uma mensagem legível.
 * Os erros de consistência entre campos já vêm redigidos em português pela API.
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

  if (score != null) {
    resultBadge.textContent = `Escore ${signedFormat.format(score)}`;
    const insideMargin = Math.abs(score) <= 1;
    resultZone.textContent = insideMargin
      ? "Dentro da margem do classificador (-1 a +1)"
      : "Fora da margem do classificador (-1 a +1)";
    resultZone.hidden = false;
  } else {
    resultBadge.textContent = "Calculado";
    resultZone.hidden = true;
  }

  renderScoreAxis(score);
  renderFactors(factors);

  resultStale.hidden = true;
  resultError.hidden = true;
  resultPlaceholder.hidden = true;
  resultContent.hidden = false;
}

/** Posiciona o marcador e a barra no eixo conforme o valor da função de decisão. */
function renderScoreAxis(score) {
  scoreAxis.hidden = score == null;
  if (score == null) {
    return;
  }
  const clamped = Math.max(-SCORE_AXIS_LIMIT, Math.min(SCORE_AXIS_LIMIT, score));
  const position = ((clamped + SCORE_AXIS_LIMIT) / (2 * SCORE_AXIS_LIMIT)) * 100;
  const fillLeft = Math.min(50, position);
  const fillWidth = Math.abs(position - 50);

  scoreValue.textContent = signedFormat.format(score);
  scoreMarker.style.left = `${position}%`;
  scoreFill.style.left = `${fillLeft}%`;
  scoreFill.style.width = `${fillWidth}%`;

  scoreCaption.textContent =
    "O zero representa a fronteira entre as classes. Na faixa hachurada de -1 a +1, " +
    "correspondente à margem do classificador, a decisão é mais próxima da fronteira.";
}

/** Lista as features que mais deslocaram o score em relação ao perfil médio do treino. */
function renderFactors(factors) {
  factorsList.replaceChildren();
  if (!Array.isArray(factors) || factors.length === 0) {
    scoreFactors.hidden = true;
    return;
  }

  const maxAbs = Math.max(...factors.map((f) => Math.abs(f.contribution)), 0.01);

  factors.forEach(({ label, contribution, direction }) => {
    const item = document.createElement("li");
    item.className = "factors__item";

    const row = document.createElement("div");
    row.className = "factors__row";

    const name = document.createElement("span");
    name.className = "factors__name";
    name.textContent = label;

    const delta = document.createElement("span");
    delta.className = `factors__delta factors__delta--${direction}`;
    const targetLabel = direction === "dropout" ? "Evasão" : "Conclusão";
    delta.textContent = `${signedFormat.format(contribution)} (${targetLabel})`;

    row.append(name, delta);

    const track = document.createElement("div");
    track.className = "factors__bar-track";
    track.setAttribute("aria-hidden", "true");

    const zero = document.createElement("span");
    zero.className = "factors__bar-zero";

    const fill = document.createElement("span");
    fill.className = `factors__bar-fill factors__bar-fill--${direction}`;
    const widthPct = Math.max(4, (Math.abs(contribution) / maxAbs) * 50);
    fill.style.width = `${widthPct.toFixed(1)}%`;

    track.append(zero, fill);
    item.append(row, track);
    factorsList.appendChild(item);
  });

  scoreFactors.hidden = false;
}

function renderError(message) {
  delete result.dataset.class;
  result.classList.remove("is-stale");
  resultBadge.textContent = "Erro";
  resultContent.hidden = true;
  resultPlaceholder.hidden = true;
  resultStale.hidden = true;
  resultError.textContent = message;
  resultError.hidden = false;
}

/** Devolve o painel de resultado ao estado inicial, sem predição nem erro. */
function showIdleState() {
  delete result.dataset.class;
  result.classList.remove("is-stale");
  resultBadge.textContent = "Aguardando envio";
  factorsList.replaceChildren();
  scoreFactors.hidden = true;
  resultStale.hidden = true;
  resultContent.hidden = true;
  resultError.hidden = true;
  resultPlaceholder.hidden = false;
}

/** Indica que o resultado exibido ficou stale (desatualizado) em relação ao formulário. */
function markResultAsStale() {
  if (resultContent.hidden) {
    return;
  }
  result.classList.add("is-stale");
  resultBadge.textContent = "Desatualizado";
  resultStale.hidden = false;
}

function clearResult() {
  formRevision += 1;
  setActivePreset(null);
  setFieldFeedback(fieldApproved, approvedErrorEl, form.elements.units_approved_1st_sem, "");
  setFieldFeedback(fieldGrade, gradeErrorEl, form.elements.units_grade_1st_sem, "");
  showIdleState();
}

async function handleSubmit(event) {
  event.preventDefault();
  validateConsistency();
  if (!form.reportValidity()) {
    return;
  }

  const revision = formRevision;
  submitButton.disabled = true;
  submitLabel.textContent = "Calculando...";
  try {
    const prediction = await requestPrediction(readForm());
    // Uma resposta que chega depois de o formulário ter sido alterado é descartada
    if (revision !== formRevision) {
      return;
    }
    renderPrediction(prediction);
    if (modelData.hidden) {
      loadModelInfo();
    }
    result.scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "nearest" });
  } catch (error) {
    if (revision === formRevision) {
      renderError(error.message);
    }
  } finally {
    submitButton.disabled = false;
    submitLabel.textContent = "Calcular predição";
  }
}

/* --------------------------------------------------------------------------
   Event listeners
   -------------------------------------------------------------------------- */

form.addEventListener("submit", handleSubmit);
form.addEventListener("reset", clearResult);
form.addEventListener("input", () => {
  setActivePreset(null);
  handleFormChange();
});

presetButtons.forEach((button) => {
  button.addEventListener("click", () => fillForm(button.dataset.example));
});

loadModelInfo();
