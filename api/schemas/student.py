"""Schema dos dados de entrada de um estudante."""

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

# Menor média que arredonda para 10, nota mínima de aprovação na escala portuguesa
MIN_PASSING_GRADE = 9.5


class StudentSchema(BaseModel):
    """Features do estudante utilizadas pelo modelo de classificação.

    Os intervalos admitidos refletem o domínio do ensino superior português e a
    faixa de valores observada nos estudantes matriculados do dataset de treino.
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

    age_at_enrollment: int = Field(
        strict=True, ge=17, le=70, description="Idade na matrícula, em anos"
    )
    admission_grade: float = Field(
        strict=True,
        ge=95,
        le=200,
        allow_inf_nan=False,
        description="Nota de admissão, de 95 a 200",
    )
    previous_qualification_grade: float = Field(
        strict=True,
        ge=95,
        le=200,
        allow_inf_nan=False,
        description="Nota da qualificação anterior, de 95 a 200",
    )
    scholarship_holder: int = Field(
        strict=True, ge=0, le=1, description="Bolsista: 1 para sim, 0 para não"
    )
    debtor: int = Field(
        strict=True,
        ge=0,
        le=1,
        description="Possui dívidas com a instituição: 1 para sim, 0 para não",
    )
    tuition_fees_up_to_date: int = Field(
        strict=True, ge=0, le=1, description="Mensalidades em dia: 1 para sim, 0 para não"
    )
    units_enrolled_1st_sem: int = Field(
        strict=True,
        ge=1,
        le=30,
        description="Unidades curriculares matriculadas no 1º semestre (mínimo de 1)",
    )
    units_evaluations_1st_sem: int = Field(
        strict=True, ge=0, le=50, description="Avaliações realizadas no 1º semestre"
    )
    units_approved_1st_sem: int = Field(
        strict=True, ge=0, le=30, description="Unidades curriculares aprovadas no 1º semestre"
    )
    units_grade_1st_sem: float = Field(
        strict=True,
        ge=0,
        le=20,
        allow_inf_nan=False,
        description="Média das notas no 1º semestre, de 0 a 20",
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
        if self.units_approved_1st_sem == 0 and self.units_grade_1st_sem > 0:
            raise PydanticCustomError(
                "inconsistent_grade",
                "A média das notas deve ser zero quando não há unidades aprovadas.",
            )
        if self.units_approved_1st_sem > 0 and self.units_grade_1st_sem < MIN_PASSING_GRADE:
            raise PydanticCustomError(
                "inconsistent_grade",
                "Quando há unidades aprovadas, a média das notas deve ser de ao menos 9,5 "
                "na escala de 0 a 20.",
            )
        return self
