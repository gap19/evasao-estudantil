"""Carga do modelo de classificação e predição da classe de um estudante."""

import hashlib
import io
import json
import math
import re
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from config import METADATA_PATH, MODEL_PATH, get_pinned_model_sha256

# Formato aceito para hashes SHA-256: 64 caracteres hexadecimais minúsculos
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

# Deslocamentos do score menores que este valor são tratados como contribuição nula
MIN_CONTRIBUTION = 1e-6


# Campos dos metadados exigidos pela carga do modelo, pela predição e pelo endpoint /model
REQUIRED_METADATA_FIELDS = (
    "model_name",
    "features",
    "target",
    "class_labels",
    "holdout_metrics",
    "training_rows",
    "holdout_rows",
    "model_sha256",
)

# Métricas de holdout exibidas pelo endpoint /model
REQUIRED_HOLDOUT_METRICS = ("accuracy", "precision", "recall", "f1")


class ModelIntegrityError(RuntimeError):
    """Indica artefatos do modelo adulterados, incompletos ou incoerentes entre si."""


def is_number(value):
    """Indica se o valor é um número finito, excluindo booleanos."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_positive_int(value):
    """Indica se o valor é um inteiro positivo, excluindo booleanos."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_filled_text(value):
    """Indica se o valor é um texto com algum conteúdo além de espaços."""
    return isinstance(value, str) and bool(value.strip())


def check_required_fields(metadata):
    """Confere se os metadados são um objeto JSON com os campos obrigatórios e seus tipos."""
    if not isinstance(metadata, dict):
        raise ModelIntegrityError("Os metadados do modelo devem ser um objeto JSON.")
    missing = [field for field in REQUIRED_METADATA_FIELDS if field not in metadata]
    if missing:
        raise ModelIntegrityError(
            f"Os metadados não contêm os campos obrigatórios: {', '.join(missing)}."
        )

    for field in ("model_name", "target", "model_sha256"):
        if not is_filled_text(metadata[field]):
            raise ModelIntegrityError(f"O campo {field} dos metadados deve ser um texto.")

    features = metadata["features"]
    if (
        not isinstance(features, list)
        or not features
        or not all(is_filled_text(feature) for feature in features)
        or len(set(features)) != len(features)
    ):
        raise ModelIntegrityError(
            "O campo features dos metadados deve ser uma lista de nomes únicos."
        )

    for field in ("training_rows", "holdout_rows"):
        if not is_positive_int(metadata[field]):
            raise ModelIntegrityError(f"O campo {field} dos metadados deve ser um inteiro positivo.")

    metrics = metadata["holdout_metrics"]
    if not isinstance(metrics, dict) or not all(
        is_number(metrics.get(name)) for name in REQUIRED_HOLDOUT_METRICS
    ):
        raise ModelIntegrityError(
            "O campo holdout_metrics dos metadados deve trazer as métricas "
            f"{', '.join(REQUIRED_HOLDOUT_METRICS)}."
        )

    labels = metadata["class_labels"]
    if not isinstance(labels, dict) or not labels or not all(map(is_filled_text, labels.values())):
        raise ModelIntegrityError("O campo class_labels dos metadados deve mapear códigos a rótulos.")
    try:
        codes = {int(key) for key in labels}
    except (TypeError, ValueError) as error:
        raise ModelIntegrityError(
            "Os códigos de class_labels nos metadados devem ser inteiros."
        ) from error
    if len(codes) != len(labels):
        raise ModelIntegrityError("O campo class_labels dos metadados repete códigos de classe.")


def normalize_sha256(value):
    """Normaliza um hash SHA-256 informado como texto e rejeita formatos inválidos."""
    normalized = value.strip().lower()
    if not SHA256_PATTERN.fullmatch(normalized):
        raise ValueError(
            "O hash SHA-256 esperado deve conter exatamente 64 caracteres hexadecimais."
        )
    return normalized


def check_metadata(pipeline, metadata):
    """Confere se os metadados descrevem as features e as classes do pipeline carregado."""
    features = metadata["features"]
    if list(getattr(pipeline, "feature_names_in_", features)) != features:
        raise ModelIntegrityError("As features dos metadados diferem das usadas no treinamento.")

    labeled_classes = {int(key) for key in metadata["class_labels"]}
    if labeled_classes != {int(label) for label in pipeline.classes_}:
        raise ModelIntegrityError("Os rótulos dos metadados diferem das classes do modelo.")

    for field, is_valid in (("feature_means", is_number), ("feature_labels", is_filled_text)):
        values = metadata.get(field)
        if values is None:
            continue
        if not isinstance(values, dict) or not all(
            feature in values and is_valid(values[feature]) for feature in features
        ):
            raise ModelIntegrityError(f"O campo {field} dos metadados não cobre todas as features.")


class DropoutPredictor:
    """Encapsula o pipeline treinado e os metadados necessários à inferência."""

    def __init__(self, pipeline, metadata):
        self._pipeline = pipeline
        self.metadata = metadata
        self.features = metadata["features"]
        self.target = metadata["target"]
        self.class_labels = {int(key): label for key, label in metadata["class_labels"].items()}

    @classmethod
    def from_artifacts(
        cls,
        model_path=MODEL_PATH,
        metadata_path=METADATA_PATH,
        expected_sha256=None,
    ):
        """Cria o preditor a partir dos artefatos exportados pelo notebook.

        Como arquivos joblib podem executar código ao serem carregados, o modelo é
        lido uma única vez e somente os bytes conferidos são desserializados. O hash
        SHA-256 desses bytes precisa coincidir com o registrado nos metadados e, se
        houver, com o hash fixado no parâmetro expected_sha256 ou na variável de
        ambiente EXPECTED_MODEL_SHA256. Os metadados também são conferidos contra
        as features e as classes do pipeline carregado.
        """
        try:
            metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ModelIntegrityError("Os metadados do modelo não contêm JSON válido.") from error
        check_required_fields(metadata)
        if expected_sha256 is None:
            expected_sha256 = get_pinned_model_sha256()
        pinned_sha256 = None if expected_sha256 is None else normalize_sha256(expected_sha256)

        model_bytes = Path(model_path).read_bytes()
        digest = hashlib.sha256(model_bytes).hexdigest()
        file_name = Path(model_path).name
        if pinned_sha256 is not None and digest != pinned_sha256:
            raise ModelIntegrityError(f"O arquivo {file_name} difere do hash SHA-256 fixado.")
        if digest != metadata["model_sha256"]:
            raise ModelIntegrityError(
                f"O arquivo {file_name} difere do hash SHA-256 registrado nos metadados."
            )

        trained_version = metadata.get("sklearn_version")
        if trained_version and trained_version != sklearn.__version__:
            warnings.warn(
                f"Modelo treinado com Scikit-Learn {trained_version}, "
                f"mas o ambiente atual executa {sklearn.__version__}.",
                UserWarning,
                stacklevel=2,
            )

        pipeline = joblib.load(io.BytesIO(model_bytes))
        check_metadata(pipeline, metadata)
        return cls(pipeline, metadata)

    def predict(self, students):
        """Prediz a classe de cada linha de um DataFrame de estudantes."""
        return self._pipeline.predict(students[self.features])

    def decision_scores(self, students):
        """Retorna o score da função de decisão de cada linha, se o modelo a oferecer.

        Valores positivos indicam a classe de evasão. Modelos sem função de
        decisão (KNN, Decision Tree e Naive Bayes) resultam em None.
        """
        if not hasattr(self._pipeline, "decision_function"):
            return None
        return self._pipeline.decision_function(students[self.features])

    def predict_student(self, student):
        """Prediz a classe de um único estudante descrito por um dicionário.

        Retorna o código da classe, o seu label e o score da função de decisão.
        """
        frame = pd.DataFrame([student])
        prediction = int(self.predict(frame)[0])
        scores = self.decision_scores(frame)
        score = None if scores is None else float(scores[0])
        return prediction, self.class_labels[prediction], score

    def explain_student(self, student, top_n=3):
        """Retorna as features que mais deslocaram o score em relação à média do treino.

        O score é recalculado trocando, uma de cada vez, a feature do perfil médio
        pelo valor do estudante. A decomposição é exata para o SVM com kernel linear
        exportado pelo notebook, cujo pré-processamento transforma cada feature de
        forma independente; para outros modelos, ou sem médias de referência nos
        metadados, devolve lista vazia.
        """
        estimator = self._pipeline[-1] if hasattr(self._pipeline, "__getitem__") else None
        feature_means = self.metadata.get("feature_means")
        if (
            estimator is None
            or getattr(estimator, "kernel", None) != "linear"
            or not hasattr(self._pipeline, "decision_function")
            or not feature_means
        ):
            return []

        baseline = {feature: feature_means[feature] for feature in self.features}
        rows = [baseline] + [{**baseline, feature: student[feature]} for feature in self.features]
        scores = self._pipeline.decision_function(pd.DataFrame(rows, columns=self.features))
        base_score = float(scores[0])
        labels = self.metadata.get("feature_labels") or {}

        contributions = []
        for index, feature in enumerate(self.features, start=1):
            delta = float(scores[index] - base_score)
            if abs(delta) < MIN_CONTRIBUTION:
                continue
            contributions.append(
                {
                    "feature": feature,
                    "label": labels.get(feature, feature),
                    "contribution": round(delta, 4),
                    "direction": "dropout" if delta > 0 else "completion",
                }
            )
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return contributions[:top_n]
