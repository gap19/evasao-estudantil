"""Teste de desempenho do modelo implantado.

Verifica se o modelo presente em artifacts/ atende aos requisitos mínimos de
desempenho no conjunto de teste reservado durante o treinamento. Se o modelo
for substituído por outro que não atinja qualquer um dos limites, o teste
falha e a implantação deve ser interrompida.

Os limites foram definidos a partir do desempenho estimado por validação
cruzada, com margem compatível com a variação entre partições, e situam-se
muito acima do classificador trivial, cuja acurácia é de 0,61. A evasão é a
classe positiva em todas as métricas.
"""

import pytest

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


@pytest.mark.parametrize("metric, threshold", PERFORMANCE_THRESHOLDS.items())
def test_model_meets_performance_threshold(metrics, metric, threshold):
    """Cada métrica deve atingir o limite mínimo estabelecido."""
    assert metrics[metric] >= threshold, (
        f"{metric} = {metrics[metric]:.3f} está abaixo do mínimo exigido de {threshold:.2f}"
    )
