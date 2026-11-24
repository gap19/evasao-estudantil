"""Configurações da aplicação: caminhos e integridade dos artefatos do modelo."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Arquivos exportados pelo notebook de treinamento
MODEL_PATH = ARTIFACTS_DIR / "dropout_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
HOLDOUT_PATH = ARTIFACTS_DIR / "holdout_test.csv"


def get_pinned_model_sha256():
    """Retorna o hash SHA-256 do modelo fixado na variável EXPECTED_MODEL_SHA256, se houver.

    A variável é lida no momento da carga do modelo, e não na importação deste
    módulo. Em produção, ela permite fixar o hash esperado fora do diretório de
    artefatos; quando ausente, vale o hash registrado em model_metadata.json.
    """
    return os.getenv("EXPECTED_MODEL_SHA256")
