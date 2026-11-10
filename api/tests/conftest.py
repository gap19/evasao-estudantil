"""Recursos compartilhados pelos testes."""

import pytest

from app import app
from ml import DropoutPredictor, load_holdout


@pytest.fixture(scope="session")
def predictor():
    """Preditor criado a partir dos artefatos implantados no back-end."""
    return DropoutPredictor.from_artifacts()


@pytest.fixture(scope="session")
def holdout(predictor):
    """Atributos e alvo do conjunto de teste reservado no treinamento."""
    return load_holdout(predictor.target)


@pytest.fixture()
def client():
    """Cliente de teste da API."""
    return app.test_client()


@pytest.fixture()
def valid_student():
    """Dados válidos de um estudante."""
    return {
        "age_at_enrollment": 19,
        "admission_grade": 140.0,
        "previous_qualification_grade": 145.0,
        "scholarship_holder": 1,
        "debtor": 0,
        "tuition_fees_up_to_date": 1,
        "units_enrolled_1st_sem": 6,
        "units_evaluations_1st_sem": 7,
        "units_approved_1st_sem": 6,
        "units_grade_1st_sem": 13.5,
    }
