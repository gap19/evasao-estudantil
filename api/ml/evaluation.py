"""Avaliação do desempenho do modelo em um conjunto de teste."""

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from config import HOLDOUT_PATH


def load_holdout(target, path=HOLDOUT_PATH):
    """Carrega o conjunto de teste e o separa em atributos e alvo."""
    holdout = pd.read_csv(path)
    return holdout.drop(columns=target), holdout[target]


def evaluate(predictor, features, target):
    """Calcula as métricas de desempenho, tomando a evasão como classe positiva."""
    predictions = predictor.predict(features)
    return {
        "accuracy": accuracy_score(target, predictions),
        "precision": precision_score(target, predictions, zero_division=0),
        "recall": recall_score(target, predictions, zero_division=0),
        "f1": f1_score(target, predictions, zero_division=0),
    }
