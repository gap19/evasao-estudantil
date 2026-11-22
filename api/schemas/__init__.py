"""Esquemas de entrada e saída da API."""

from schemas.model_info import ModelInfoSchema
from schemas.prediction import FactorContributionSchema, PredictionSchema
from schemas.student import StudentSchema

__all__ = [
    "FactorContributionSchema",
    "ModelInfoSchema",
    "PredictionSchema",
    "StudentSchema",
]
