"""Testes da carga do modelo e da predição."""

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


def test_tampered_model_is_rejected(tmp_path):
    """Um arquivo de modelo alterado não deve ser carregado."""
    tampered_model = tmp_path / MODEL_PATH.name
    shutil.copy(MODEL_PATH, tampered_model)
    with tampered_model.open("ab") as file:
        file.write(b"alterado")

    with pytest.raises(ModelIntegrityError):
        DropoutPredictor.from_artifacts(model_path=tampered_model, metadata_path=METADATA_PATH)
