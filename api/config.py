"""Configurações da aplicação: caminhos e integridade dos artefatos do modelo."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Arquivos exportados pelo notebook de treinamento
MODEL_PATH = ARTIFACTS_DIR / "dropout_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
HOLDOUT_PATH = ARTIFACTS_DIR / "holdout_test.csv"

# Resumo SHA-256 opcional fixado por variável de ambiente para ambientes de produção;
# quando ausente, utiliza-se o valor registrado em model_metadata.json.
EXPECTED_MODEL_SHA256 = os.getenv("EXPECTED_MODEL_SHA256")
