"""Esquema do resultado de uma predição."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class PredictionSchema(BaseModel):
    """Classe predita pelo modelo para um estudante."""

    prediction: Literal[0, 1] = Field(
        description="Código da classe: 1 para evasão, 0 para conclusão"
    )
    label: str = Field(description="Rótulo da classe predita")
    decision_score: Optional[float] = Field(
        default=None,
        description=(
            "Valor da função de decisão do modelo; positivo indica evasão. "
            "Nulo quando o modelo não oferece função de decisão."
        ),
    )
