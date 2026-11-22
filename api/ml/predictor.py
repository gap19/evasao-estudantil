"""Carga do modelo de classificação e predição da classe de um estudante."""

import hashlib
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from config import EXPECTED_MODEL_SHA256, METADATA_PATH, MODEL_PATH


class ModelIntegrityError(RuntimeError):
    """Indica que o arquivo do modelo difere do resumo criptográfico esperado."""


class DropoutPredictor:
    """Encapsula o pipeline treinado e os metadados necessários à predição."""

    def __init__(self, pipeline, metadata):
        self._pipeline = pipeline
        self.metadata = metadata
        self.features = metadata["features"]
        self.target = metadata["target"]
        self.class_labels = {int(key): label for key, label in metadata["class_labels"].items()}

    @classmethod
    def from_artifacts(
        cls,
        model_path=MODEL_PATH,
        metadata_path=METADATA_PATH,
        expected_sha256=EXPECTED_MODEL_SHA256,
    ):
        """Cria o preditor a partir dos arquivos exportados pelo notebook.

        O arquivo do modelo só é desserializado depois de conferido o seu resumo
        SHA-256, pois arquivos joblib podem executar código ao serem carregados.
        """
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        reference_sha256 = expected_sha256 or metadata["model_sha256"]
        digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
        if digest != reference_sha256:
            raise ModelIntegrityError(
                f"O arquivo {Path(model_path).name} difere do resumo SHA-256 esperado."
            )

        trained_version = metadata.get("sklearn_version")
        if trained_version and trained_version != sklearn.__version__:
            warnings.warn(
                f"Modelo treinado com Scikit-Learn {trained_version}, "
                f"mas o ambiente atual executa {sklearn.__version__}.",
                UserWarning,
                stacklevel=2,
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

    def explain_student(self, student, top_n=3):
        """Retorna os atributos que mais deslocaram o escore em relação à média do treino.

        Calcula a decomposição aditiva exata para classificadores lineares com função
        de decisão; devolve lista vazia quando o modelo implantado não é linear.
        """
        estimator = self._pipeline[-1] if hasattr(self._pipeline, "__getitem__") else None
        feature_means = self.metadata.get("feature_means")
        if (
            estimator is None
            or getattr(estimator, "kernel", None) != "linear"
            or not hasattr(self._pipeline, "decision_function")
            or not feature_means
        ):
            return []

        baseline = {feature: feature_means[feature] for feature in self.features}
        rows = [baseline] + [{**baseline, feature: student[feature]} for feature in self.features]
        scores = self._pipeline.decision_function(pd.DataFrame(rows, columns=self.features))
        base_score = float(scores[0])
        labels = self.metadata.get("feature_labels", {})

        contributions = []
        for index, feature in enumerate(self.features, start=1):
            delta = float(scores[index] - base_score)
            if abs(delta) < 1e-6:
                continue
            contributions.append(
                {
                    "feature": feature,
                    "label": labels.get(feature, feature),
                    "contribution": round(delta, 4),
                    "direction": "dropout" if delta > 0 else "completion",
                }
            )
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return contributions[:top_n]
