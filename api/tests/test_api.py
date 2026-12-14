"""Testes dos endpoints da API."""

import json
from http import HTTPStatus

import pytest


def reject_non_finite(token):
    """Rejeita NaN e Infinity, que o parser do Python aceita, mas o padrão JSON não."""
    raise ValueError(f"Token fora do padrão JSON: {token}")


def test_predict_returns_class_for_valid_student(client, predictor, valid_student):
    """Payloads válidos devem resultar em uma classe predita com label e fatores."""
    response = client.post("/predict", json=valid_student)

    assert response.status_code == HTTPStatus.OK
    body = response.get_json()
    assert body["prediction"] in (0, 1)
    assert body["label"] == predictor.class_labels[body["prediction"]]
    if predictor.metadata["hyperparameters"].get("kernel") == "linear":
        assert body["top_factors"]
        assert {"feature", "label", "contribution", "direction"} <= set(body["top_factors"][0])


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


def test_predict_accepts_integers_in_float_fields(client, valid_student):
    """Inteiros JSON válidos em campos float devem ser aceitos normalmente."""
    payload = {
        **valid_student,
        "admission_grade": 140,
        "previous_qualification_grade": 145,
        "units_grade_1st_sem": 14,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == HTTPStatus.OK


@pytest.mark.parametrize(
    ("changes", "error_type"),
    [
        ({"age_at_enrollment": 10}, "greater_than_equal"),
        ({"admission_grade": 50}, "greater_than_equal"),
        ({"admission_grade": 250}, "less_than_equal"),
        ({"scholarship_holder": 2}, "less_than_equal"),
        ({"scholarship_holder": True}, "int_type"),
        ({"admission_grade": True}, "float_type"),
        ({"units_approved_1st_sem": 0, "units_grade_1st_sem": False}, "float_type"),
        ({"previous_qualification_grade": False}, "float_type"),
        ({"admission_grade": "140.5"}, "float_type"),
        ({"previous_qualification_grade": "145"}, "float_type"),
        ({"units_grade_1st_sem": "13.5"}, "float_type"),
        ({"units_grade_1st_sem": "doze"}, "float_type"),
        (
            {
                "units_enrolled_1st_sem": 0,
                "units_evaluations_1st_sem": 0,
                "units_approved_1st_sem": 0,
                "units_grade_1st_sem": 0,
            },
            "greater_than_equal",
        ),
        (
            {"units_evaluations_1st_sem": 10, "units_approved_1st_sem": 8},
            "inconsistent_units",
        ),
        (
            {"units_evaluations_1st_sem": 4, "units_approved_1st_sem": 5},
            "inconsistent_evaluations",
        ),
        ({"units_approved_1st_sem": 0}, "inconsistent_grade"),
        ({"units_grade_1st_sem": 5.0}, "inconsistent_grade"),
        ({"unexpected_field": 1}, "extra_forbidden"),
    ],
    ids=[
        "idade abaixo do mínimo",
        "nota de admissão abaixo do mínimo",
        "nota acima da escala",
        "indicador não binário",
        "booleano em indicador binário",
        "booleano verdadeiro em campo decimal",
        "booleano falso em média semestral",
        "booleano falso em qualificação anterior",
        "string numérica em nota de admissão",
        "string numérica em qualificação anterior",
        "string numérica em média semestral",
        "tipo inválido",
        "sem matrícula no semestre",
        "aprovadas acima das matriculadas",
        "aprovadas acima das avaliações",
        "média positiva sem aprovações",
        "média abaixo do mínimo de aprovação",
        "campo não previsto",
    ],
)
def test_predict_rejects_invalid_data(client, valid_student, changes, error_type):
    """Cada input inválido deve ser rejeitado com status 422 pela regra correspondente."""
    response = client.post("/predict", json={**valid_student, **changes})

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert [error["type"] for error in response.get_json()] == [error_type]


def test_predict_rejects_missing_field(client, valid_student):
    """A ausência de um campo obrigatório no payload deve ser rejeitada com status 422."""
    del valid_student["debtor"]

    response = client.post("/predict", json=valid_student)

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert [error["type"] for error in response.get_json()] == ["missing"]


def test_validation_errors_omit_submitted_values(client):
    """As respostas 422 devem ser JSON estrito e não devolver os valores enviados."""
    response = client.post(
        "/predict", data='{"admission_grade": 1e400}', content_type="application/json"
    )

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    errors = json.loads(response.get_data(as_text=True), parse_constant=reject_non_finite)
    assert all(set(error) == {"type", "loc", "msg"} for error in errors)
    assert any(
        error["type"] == "finite_number" and error["loc"] == ["admission_grade"]
        for error in errors
    )


def test_predict_rejects_oversized_body(client):
    """Corpos acima do limite, como JSON com aninhamento profundo, devem resultar em 413."""
    response = client.post("/predict", data="[" * 20_000, content_type="application/json")

    assert response.status_code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    assert response.is_json
    assert "error" in response.get_json()


@pytest.mark.parametrize(
    "payload",
    ['{"age_at_enrollment": }', "[1, 2, 3]", "null"],
    ids=["JSON malformado", "lista", "nulo"],
)
def test_predict_rejects_malformed_or_non_object_json(client, payload):
    """JSON inválido ou que não seja um objeto deve resultar em 422 sem eco do conteúdo."""
    response = client.post("/predict", data=payload, content_type="application/json")

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    errors = response.get_json()
    assert errors
    assert all(set(error) == {"type", "loc", "msg"} for error in errors)


def test_home_redirects_to_openapi(client):
    """A raiz da API deve redirecionar para a documentação interativa."""
    response = client.get("/")

    assert response.status_code == HTTPStatus.FOUND
    assert response.headers["Location"].endswith("/openapi")


def test_model_info_reports_holdout_metrics(client):
    """O endpoint /model deve identificar o modelo e as suas métricas no holdout."""
    response = client.get("/model")

    assert response.status_code == HTTPStatus.OK
    body = response.get_json()
    assert body["model_name"]
    assert {"accuracy", "precision", "recall", "f1"} <= set(body["holdout_metrics"])
