"""Testes da carga do modelo e da predição."""

import hashlib
import json
import shutil

import pandas as pd
import pytest

from config import METADATA_PATH, MODEL_PATH
from ml import DropoutPredictor, ModelIntegrityError

PINNED_SHA256_VARIABLE = "EXPECTED_MODEL_SHA256"
FEATURE_NAMES = json.loads(METADATA_PATH.read_text(encoding="utf-8"))["features"]


def write_metadata(directory, **changes):
    """Grava uma cópia dos metadados com as alterações indicadas e devolve o seu caminho."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metadata.update(changes)
    path = directory / METADATA_PATH.name
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return path


def test_predictions_are_known_classes(predictor, holdout):
    """O modelo deve produzir apenas as classes previstas nos metadados."""
    features, _ = holdout
    assert set(predictor.predict(features)) <= set(predictor.class_labels)


def test_predict_student_returns_class_and_label(predictor, valid_student):
    """A predição individual deve devolver o código da classe e o label correspondente."""
    prediction, label, _ = predictor.predict_student(valid_student)
    assert label == predictor.class_labels[prediction]


def test_prediction_ignores_column_order(predictor, valid_student):
    """A ordem em que as features são informadas não deve alterar a predição."""
    reordered = pd.DataFrame([dict(reversed(valid_student.items()))])
    assert predictor.predict(reordered)[0] == predictor.predict_student(valid_student)[0]


def test_explain_student_matches_additive_decomposition(predictor, valid_student):
    """No modelo linear, a soma das contribuições deve igualar o desvio em relação à média."""
    if predictor.metadata["hyperparameters"].get("kernel") != "linear":
        pytest.skip("A decomposição aditiva se aplica apenas ao SVM com kernel linear.")

    all_factors = predictor.explain_student(valid_student, top_n=len(predictor.features))
    _, _, student_score = predictor.predict_student(valid_student)
    _, _, mean_score = predictor.predict_student(predictor.metadata["feature_means"])
    total_contribution = sum(item["contribution"] for item in all_factors)

    assert all_factors
    assert total_contribution == pytest.approx(student_score - mean_score, abs=1e-3)


def test_tampered_model_is_rejected(tmp_path):
    """Um artefato de modelo adulterado não deve ser carregado."""
    tampered_model = tmp_path / MODEL_PATH.name
    shutil.copy(MODEL_PATH, tampered_model)
    with tampered_model.open("ab") as file:
        file.write(b"alterado")

    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(model_path=tampered_model, metadata_path=METADATA_PATH)


def test_pinned_hash_from_environment_is_normalized(monkeypatch):
    """O hash fixado por variável de ambiente deve aceitar maiúsculas e espaços nas bordas."""
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    monkeypatch.setenv(PINNED_SHA256_VARIABLE, f" {digest.upper()}\n")

    assert DropoutPredictor.from_artifacts().features


def test_mismatched_pinned_hash_is_rejected(monkeypatch):
    """Um hash fixado por variável de ambiente que divirja do arquivo deve bloquear a carga."""
    monkeypatch.setenv(PINNED_SHA256_VARIABLE, "0" * 64)

    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts()


@pytest.mark.parametrize(
    "pinned_value",
    ["", "abc123", f"{'0' * 64}  dropout_model.joblib"],
    ids=["valor vazio", "hash incompleto", "saída do sha256sum"],
)
def test_malformed_pinned_hash_is_rejected(monkeypatch, pinned_value):
    """Um hash fixado em formato inválido deve impedir a carga em vez de ser ignorado."""
    monkeypatch.setenv(PINNED_SHA256_VARIABLE, pinned_value)

    with pytest.raises(ValueError, match="64 caracteres"):
        DropoutPredictor.from_artifacts()


def test_stale_metadata_is_rejected_with_pinned_hash(tmp_path):
    """Mesmo com o hash fixado, metadados de outro artefato devem bloquear a carga."""
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    stale_metadata = write_metadata(tmp_path, model_sha256="f" * 64)

    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(metadata_path=stale_metadata, expected_sha256=digest)


@pytest.mark.parametrize(
    "changes",
    [
        {"class_labels": {"0": "Conclusão", "2": "Evasão"}},
        {"features": ["age_at_enrollment", "admission_grade"]},
        {"feature_means": {"age_at_enrollment": 23.5}},
        {"class_labels": ["0", "1"]},
        {"class_labels": {"zero": "Conclusão", "1": "Evasão"}},
        {"feature_means": FEATURE_NAMES},
        {"feature_labels": FEATURE_NAMES},
        {"holdout_metrics": {"accuracy": 0.88}},
    ],
    ids=[
        "classes divergentes",
        "features divergentes",
        "médias incompletas",
        "rótulos em lista",
        "classe não inteira",
        "médias em lista",
        "rótulos de features em lista",
        "métricas incompletas",
    ],
)
def test_inconsistent_metadata_is_rejected(tmp_path, changes):
    """Metadados incoerentes com o pipeline carregado devem bloquear a carga."""
    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(metadata_path=write_metadata(tmp_path, **changes))


@pytest.mark.parametrize("field", ["model_sha256", "class_labels", "holdout_metrics"])
def test_incomplete_metadata_is_rejected(tmp_path, field):
    """Metadados sem um campo obrigatório devem bloquear a carga com erro de integridade."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    del metadata[field]
    incomplete_metadata = tmp_path / METADATA_PATH.name
    incomplete_metadata.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ModelIntegrityError, match=field):
        DropoutPredictor.from_artifacts(metadata_path=incomplete_metadata)


def test_corrupted_metadata_json_is_rejected(tmp_path):
    """Metadados que não sejam um JSON válido devem bloquear a carga com erro de integridade."""
    corrupted_metadata = tmp_path / METADATA_PATH.name
    corrupted_metadata.write_text("{invalido", encoding="utf-8")

    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(metadata_path=corrupted_metadata)


def test_sklearn_version_mismatch_emits_warning(tmp_path):
    """Uma divergência na versão do Scikit-Learn deve emitir warning na carga."""
    custom_metadata = write_metadata(tmp_path, sklearn_version="0.0.0")

    with pytest.warns(UserWarning, match="Scikit-Learn"):
        DropoutPredictor.from_artifacts(model_path=MODEL_PATH, metadata_path=custom_metadata)
