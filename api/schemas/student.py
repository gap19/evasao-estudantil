"""Esquema dos dados de entrada de um estudante."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError


class StudentSchema(BaseModel):
    """Atributos do estudante utilizados pelo modelo de classificação.

    Os intervalos admitidos correspondem às escalas dos atributos e à faixa de
    valores observada nos dados de treinamento.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age_at_enrollment": 19,
                "admission_grade": 140.0,
                "previous_qualification_grade": 145.0,
                "scholarship_holder": 1,
                "debtor": 0,
                "tuition_fees_up_to_date": 1,
                "units_enrolled_1st_sem": 6,
                "units_evaluations_1st_sem": 7,
                "units_approved_1st_sem": 6,
                "units_grade_1st_sem": 13.5,
            }
        },
    )

    age_at_enrollment: int = Field(ge=17, le=70, description="Idade na matrícula, em anos")
    admission_grade: float = Field(ge=0, le=200, description="Nota de admissão, de 0 a 200")
    previous_qualification_grade: float = Field(
        ge=0, le=200, description="Nota da qualificação anterior, de 0 a 200"
    )
    scholarship_holder: Literal[0, 1] = Field(description="Bolsista: 1 para sim, 0 para não")
    debtor: Literal[0, 1] = Field(
        description="Possui dívidas com a instituição: 1 para sim, 0 para não"
    )
    tuition_fees_up_to_date: Literal[0, 1] = Field(
        description="Mensalidades em dia: 1 para sim, 0 para não"
    )
    units_enrolled_1st_sem: int = Field(
        ge=0, le=30, description="Unidades curriculares matriculadas no 1º semestre"
    )
    units_evaluations_1st_sem: int = Field(
        ge=0, le=50, description="Avaliações realizadas no 1º semestre"
    )
    units_approved_1st_sem: int = Field(
        ge=0, le=30, description="Unidades curriculares aprovadas no 1º semestre"
    )
    units_grade_1st_sem: float = Field(
        ge=0, le=20, description="Média das notas no 1º semestre, de 0 a 20"
    )

    @model_validator(mode="after")
    def check_first_semester_consistency(self):
        """Verifica as regras de consistência entre os campos do primeiro semestre."""
        if self.units_approved_1st_sem > self.units_enrolled_1st_sem:
            raise PydanticCustomError(
                "inconsistent_units",
                "As unidades aprovadas não podem exceder as unidades matriculadas.",
            )
        if self.units_approved_1st_sem > self.units_evaluations_1st_sem:
            raise PydanticCustomError(
                "inconsistent_evaluations",
                "As unidades aprovadas não podem exceder as avaliações realizadas.",
            )
        if (self.units_approved_1st_sem == 0) != (self.units_grade_1st_sem == 0):
            raise PydanticCustomError(
                "inconsistent_grade",
                "A média das notas deve ser zero se, e somente se, não houver unidades aprovadas.",
            )
        return self
