"""Testes da carga do modelo e da predição."""

import json
import shutil

import pandas as pd
import pytest

from config import METADATA_PATH, MODEL_PATH
from ml import DropoutPredictor, ModelIntegrityError


def test_predictions_are_known_classes(predictor, holdout):
    """O modelo deve produzir apenas as classes previstas nos metadados."""
    features, _ = holdout
    assert set(predictor.predict(features)) <= set(predictor.class_labels)


def test_predict_student_returns_class_and_label(predictor, valid_student):
    """A predição individual deve devolver o código da classe e o rótulo correspondente."""
    prediction, label, _ = predictor.predict_student(valid_student)
    assert label == predictor.class_labels[prediction]


def test_prediction_ignores_column_order(predictor, valid_student):
    """A ordem em que os atributos são informados não deve alterar a predição."""
    reordered = pd.DataFrame([dict(reversed(valid_student.items()))])
    assert predictor.predict(reordered)[0] == predictor.predict_student(valid_student)[0]


def test_explain_student_matches_additive_decomposition(predictor, valid_student):
    """Para modelos lineares, a soma de todas as contribuições iguala o desvio em relação à média."""
    all_factors = predictor.explain_student(valid_student, top_n=len(predictor.features))
    if not all_factors:
        pytest.skip("O modelo implantado não é linear ou não expõe médias de referência.")

    _, _, student_score = predictor.predict_student(valid_student)
    _, _, mean_score = predictor.predict_student(predictor.metadata["feature_means"])
    total_contribution = sum(item["contribution"] for item in all_factors)
    assert total_contribution == pytest.approx(student_score - mean_score, abs=1e-3)


def test_tampered_model_is_rejected(tmp_path):
    """Um arquivo de modelo alterado não deve ser carregado."""
    tampered_model = tmp_path / MODEL_PATH.name
    shutil.copy(MODEL_PATH, tampered_model)
    with tampered_model.open("ab") as file:
        file.write(b"alterado")

    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(model_path=tampered_model, metadata_path=METADATA_PATH)


def test_mismatched_pinned_hash_is_rejected():
    """Um resumo SHA-256 fixado externamente que divirja do arquivo deve bloquear a carga."""
    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(expected_sha256="0" * 64)


def test_sklearn_version_mismatch_emits_warning(tmp_path):
    """Uma divergência na versão do Scikit-Learn deve produzir alerta na carga."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metadata["sklearn_version"] = "0.0.0"
    custom_metadata = tmp_path / METADATA_PATH.name
    custom_metadata.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.warns(UserWarning, match="Scikit-Learn"):
        DropoutPredictor.from_artifacts(model_path=MODEL_PATH, metadata_path=custom_metadata)
