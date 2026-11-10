"""Configurações da aplicação: caminhos dos artefatos do modelo."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Arquivos exportados pelo notebook de treinamento
MODEL_PATH = ARTIFACTS_DIR / "dropout_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
HOLDOUT_PATH = ARTIFACTS_DIR / "holdout_test.csv"
