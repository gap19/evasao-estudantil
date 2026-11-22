"""Teste de desempenho e integridade da avaliação do modelo implantado.

Verifica se o conjunto de teste e os metadados em artifacts/ estão íntegros e
consistentes entre si, e se o modelo implantado atende aos pisos obrigatórios
de desempenho no holdout reservado durante o treinamento. Se o modelo for
substituído por outro que não atinja qualquer um dos pisos, ou se houver
divergência em relação ao holdout registrado nos metadados, o teste falha e a
implantação deve ser interrompida.

Os pisos estabelecem margens operacionais abaixo das médias da validação
cruzada de 10 partições (folgas de 0,045 em acurácia e precisão, 0,124 em
revocação e 0,078 em F1, equivalentes a cerca de 0,03 a 0,06 abaixo dos valores
observados no holdout), situando-se muito acima do classificador trivial
(acurácia de 0,614). Entre os quatro algoritmos otimizados no estudo, apenas o
SVM linear (F1 = 0,830) e a Árvore de Classificação podada (F1 = 0,821)
atendem simultaneamente aos quatro requisitos, enquanto KNN e Naive Bayes são
reprovados. A evasão é a classe positiva em todas as métricas.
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
