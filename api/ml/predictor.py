"""Carga do modelo de classificação e predição da classe de um estudante."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from config import METADATA_PATH, MODEL_PATH


class ModelIntegrityError(RuntimeError):
    """Indica que o arquivo do modelo difere do registrado nos metadados."""


class DropoutPredictor:
    """Encapsula o pipeline treinado e os metadados necessários à predição."""

    def __init__(self, pipeline, metadata):
        self._pipeline = pipeline
        self.metadata = metadata
        self.features = metadata["features"]
        self.target = metadata["target"]
        self.class_labels = {int(key): label for key, label in metadata["class_labels"].items()}

    @classmethod
    def from_artifacts(cls, model_path=MODEL_PATH, metadata_path=METADATA_PATH):
        """Cria o preditor a partir dos arquivos exportados pelo notebook.

        O arquivo do modelo só é desserializado depois de conferido o seu resumo
        SHA-256, pois arquivos joblib podem executar código ao serem carregados.
        """
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
        if digest != metadata["model_sha256"]:
            raise ModelIntegrityError(
                f"O arquivo {Path(model_path).name} difere do resumo SHA-256 dos metadados."
            )
        return cls(joblib.load(model_path), metadata)

    def predict(self, students):
        """Prediz a classe de cada linha de um DataFrame de estudantes."""
        return self._pipeline.predict(students[self.features])

    def decision_scores(self, students):
        """Retorna o valor da função de decisão de cada linha, se o modelo a oferecer.

        Valores positivos indicam a classe de evasão. Modelos sem função de
        decisão (KNN, árvore e Naive Bayes) resultam em None.
        """
        if not hasattr(self._pipeline, "decision_function"):
            return None
        return self._pipeline.decision_function(students[self.features])

    def predict_student(self, student):
        """Prediz a classe de um único estudante descrito por um dicionário.

        Retorna o código da classe, o seu rótulo e o valor da função de decisão.
        """
        frame = pd.DataFrame([student])
        prediction = int(self.predict(frame)[0])
        scores = self.decision_scores(frame)
        score = None if scores is None else float(scores[0])
        return prediction, self.class_labels[prediction], score
