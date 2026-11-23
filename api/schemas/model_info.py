"""Schema das informações do modelo em uso."""

from pydantic import BaseModel, Field


class ModelInfoSchema(BaseModel):
    """Identificação do modelo carregado e desempenho no conjunto de holdout."""

    model_name: str = Field(description="Algoritmo do modelo")
    training_rows: int = Field(description="Número de registros utilizados no treinamento")
    holdout_rows: int = Field(description="Número de registros do conjunto de teste")
    holdout_metrics: dict[str, float] = Field(
        description="Métricas no conjunto de teste, com a evasão como classe positiva"
    )
