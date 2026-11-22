"""Testes de desempenho e integridade do modelo implantado.

Estes testes verificam se o arquivo do conjunto de teste e os metadados em
artifacts/ estão íntegros e coerentes entre si, além de checar se o modelo
atinge os valores mínimos exigidos em acurácia, precisão, revocação e F1. Caso
um novo modelo não alcance algum desses limites ou apresente divergência em
relação aos metadados, o teste falha antes da implantação.

Os valores mínimos adotados deixam uma margem operacional abaixo das médias da
validação cruzada de 10 partições (diferenças de 0,045 em acurácia e precisão,
0,124 em revocação e 0,078 em F1, equivalentes a cerca de 0,03 a 0,06 abaixo do
observado no conjunto de teste) e ficam bem acima do classificador majoritário
(acurácia de 0,614). Entre os quatro algoritmos ajustados no notebook, apenas o
SVM linear (F1 = 0,830) e a Árvore de Classificação podada (F1 = 0,821) atendem
aos quatro critérios ao mesmo tempo, enquanto KNN e Naive Bayes são reprovados.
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

# Tamanho mínimo do conjunto de teste para que as métricas sejam confiáveis
MIN_HOLDOUT_ROWS = 500


@pytest.fixture(scope="module")
def metrics(predictor, holdout):
    """Métricas do modelo implantado no conjunto de teste."""
    features, target = holdout
    return evaluate(predictor, features, target)


def test_holdout_is_representative(predictor, holdout):
    """O conjunto de teste deve ter tamanho suficiente e conter as duas classes."""
    features, target = holdout
    assert len(features) >= MIN_HOLDOUT_ROWS
    assert list(features.columns) == predictor.features
    assert set(target.unique()) == {0, 1}


def test_holdout_matches_metadata_integrity(predictor, holdout):
    """O arquivo de holdout deve corresponder ao resumo SHA-256 e à contagem dos metadados."""
    features, _ = holdout
    digest = hashlib.sha256(HOLDOUT_PATH.read_bytes()).hexdigest()
    assert digest == predictor.metadata["holdout_sha256"]
    assert len(features) == predictor.metadata["holdout_rows"]


def test_evaluated_metrics_match_metadata(predictor, metrics):
    """As métricas recalculadas no holdout devem coincidir com as registradas nos metadados."""
    recorded = predictor.metadata["holdout_metrics"]
    for metric, value in metrics.items():
        assert round(value, 4) == pytest.approx(recorded[metric], abs=1e-4)


@pytest.mark.parametrize("metric, threshold", PERFORMANCE_THRESHOLDS.items())
def test_model_meets_performance_threshold(metrics, metric, threshold):
    """Cada métrica deve atingir o limite mínimo estabelecido."""
    assert metrics[metric] >= threshold, (
        f"{metric} = {metrics[metric]:.3f} está abaixo do mínimo exigido de {threshold:.2f}"
    )
