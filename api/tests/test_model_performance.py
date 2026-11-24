"""Testes de desempenho e integridade do modelo.

Estes testes verificam se o arquivo de holdout em artifacts/ é o conjunto de
referência fixado nesta suíte e se os metadados são coerentes com ele, além de
checar se o modelo atinge os thresholds mínimos exigidos em acurácia, precisão,
recall e F1-score. Caso um novo modelo não alcance algum desses limites, venha
acompanhado de outro conjunto de teste ou apresente divergência em relação aos
metadados, o teste falha antes do deploy.

Os valores mínimos adotados deixam uma margem operacional abaixo das médias da
validação cruzada de 10 folds (diferenças de 0,045 em acurácia e precisão,
0,124 em recall e 0,078 em F1-score, equivalentes a cerca de 0,03 a 0,06 abaixo
do observado no holdout) e ficam bem acima do baseline majoritário (acurácia de
0,614). Entre os quatro algoritmos otimizados no notebook, apenas o SVM linear
(F1-score = 0,830) e a Decision Tree podada (F1-score = 0,821) atendem aos
quatro critérios ao mesmo tempo, enquanto KNN e Naive Bayes são reprovados.
A evasão é tratada como classe positiva em todas as métricas.
"""

import hashlib

import pytest

from config import HOLDOUT_PATH
from ml import evaluate

PERFORMANCE_THRESHOLDS = {
    "accuracy": 0.85,
    "precision": 0.85,
    "recall": 0.70,
    "f1": 0.78,
}

# Tamanho mínimo do conjunto de holdout para que as métricas sejam confiáveis
MIN_HOLDOUT_ROWS = 500

# Hash SHA-256 do holdout de referência, fixado na própria suíte para que um modelo
# substituto seja sempre avaliado no mesmo conjunto de teste, ainda que o arquivo de
# holdout e os metadados também tenham sido trocados
REFERENCE_HOLDOUT_SHA256 = "c98551e5ac48684ff0e30ff055b2cb17da3fc5bd60c3f8b961f0e67dcba5baa8"


@pytest.fixture(scope="module")
def metrics(predictor, holdout):
    """Métricas do modelo em uso no conjunto de holdout."""
    features, target = holdout
    return evaluate(predictor, features, target)


def test_holdout_is_representative(predictor, holdout):
    """O conjunto de holdout deve ter tamanho suficiente e conter as duas classes."""
    features, target = holdout
    assert len(features) >= MIN_HOLDOUT_ROWS
    assert list(features.columns) == predictor.features
    assert set(target.unique()) == {0, 1}


def test_holdout_matches_reference(predictor, holdout):
    """O holdout deve ser o conjunto de referência, e os metadados devem descrevê-lo."""
    features, _ = holdout
    digest = hashlib.sha256(HOLDOUT_PATH.read_bytes()).hexdigest()
    assert digest == REFERENCE_HOLDOUT_SHA256
    assert predictor.metadata["holdout_sha256"] == REFERENCE_HOLDOUT_SHA256
    assert len(features) == predictor.metadata["holdout_rows"]


def test_evaluated_metrics_match_metadata(predictor, metrics):
    """As métricas recalculadas no holdout devem coincidir com as registradas nos metadados."""
    recorded = predictor.metadata["holdout_metrics"]
    for metric, value in metrics.items():
        assert round(value, 4) == pytest.approx(recorded[metric], abs=1e-4)


@pytest.mark.parametrize("metric, threshold", PERFORMANCE_THRESHOLDS.items())
def test_model_meets_performance_threshold(metrics, metric, threshold):
    """Cada métrica deve atingir o threshold mínimo estabelecido."""
    assert metrics[metric] >= threshold, (
        f"{metric} = {metrics[metric]:.3f} está abaixo do mínimo exigido de {threshold:.2f}"
    )
