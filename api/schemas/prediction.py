"""Esquema do resultado de uma predição."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class FactorContributionSchema(BaseModel):
    """Contribuição individual de um atributo para a função de decisão."""

    feature: str = Field(description="Identificador interno do atributo")
    label: str = Field(description="Rótulo do atributo em português")
    contribution: float = Field(
        description=(
            "Deslocamento na função de decisão em relação ao perfil médio do treino; "
            "positivo aproxima da evasão e negativo aproxima da conclusão"
        )
    )
    direction: Literal["dropout", "completion"] = Field(
        description="Sentido da contribuição: dropout (evasão) ou completion (conclusão)"
    )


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
    top_factors: list[FactorContributionSchema] = Field(
        default_factory=list,
        description="Principais atributos que pesaram no escore desta predição",
    )
