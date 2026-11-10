"""Testes das rotas da API."""

import pytest


def test_predict_returns_class_for_valid_student(client, valid_student):
    """Dados válidos devem resultar em uma classe predita com o rótulo correspondente."""
    response = client.post("/predict", json=valid_student)

    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("Conclusão", "Evasão")


def test_predict_distinguishes_contrasting_profiles(client, valid_student):
    """Perfis opostos de desempenho e situação financeira devem receber classes distintas."""
    at_risk_student = {
        **valid_student,
        "scholarship_holder": 0,
        "debtor": 1,
        "tuition_fees_up_to_date": 0,
        "units_approved_1st_sem": 0,
        "units_grade_1st_sem": 0.0,
    }

    favorable = client.post("/predict", json=valid_student).get_json()
    at_risk = client.post("/predict", json=at_risk_student).get_json()

    assert favorable["label"] == "Conclusão"
    assert at_risk["label"] == "Evasão"


@pytest.mark.parametrize(
    "changes",
    [
        {"age_at_enrollment": 10},
        {"admission_grade": 250},
        {"scholarship_holder": 2},
        {"units_grade_1st_sem": "doze"},
        {"units_approved_1st_sem": 9},
        {"units_approved_1st_sem": 0},
        {"unexpected_field": 1},
    ],
    ids=[
        "idade abaixo do mínimo",
        "nota acima da escala",
        "indicador não binário",
        "tipo inválido",
        "aprovadas acima das matriculadas",
        "média positiva sem aprovações",
        "campo não previsto",
    ],
)
def test_predict_rejects_invalid_data(client, valid_student, changes):
    """Entradas fora do domínio ou inconsistentes devem ser rejeitadas com status 422."""
    response = client.post("/predict", json={**valid_student, **changes})

    assert response.status_code == 422


def test_predict_rejects_missing_field(client, valid_student):
    """A ausência de um atributo obrigatório deve ser rejeitada com status 422."""
    del valid_student["debtor"]

    response = client.post("/predict", json=valid_student)

    assert response.status_code == 422


def test_model_info_reports_holdout_metrics(client):
    """A rota de informações deve identificar o modelo e as suas métricas no teste."""
    response = client.get("/model")

    assert response.status_code == 200
    body = response.get_json()
    assert body["model_name"]
    assert {"accuracy", "precision", "recall", "f1"} <= set(body["holdout_metrics"])
