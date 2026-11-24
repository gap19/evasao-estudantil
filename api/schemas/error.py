"""Schema das respostas de erro de validação."""

from pydantic import BaseModel, Field


class ValidationErrorSchema(BaseModel):
    """Erro de validação de um campo ou de uma regra que envolve vários campos.

    A resposta descreve o problema sem devolver os valores enviados pelo cliente.
    """

    type: str = Field(description="Identificador do tipo de erro")
    loc: list[str | int] = Field(
        description="Localização do campo com erro; vazia nas regras entre campos"
    )
    msg: str = Field(description="Descrição do erro")
