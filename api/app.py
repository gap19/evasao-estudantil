"""API de predição de evasão estudantil.

Carrega o modelo de classificação exportado pelo notebook e expõe um endpoint
que recebe os dados de um estudante e devolve a classe predita. A aplicação é
stateless: nenhum dado recebido é persistido.
"""

from http import HTTPStatus

from flask import jsonify, make_response, redirect
from flask_cors import CORS
from flask_openapi3 import Info, OpenAPI, Tag

from ml import DropoutPredictor
from schemas import ModelInfoSchema, PredictionSchema, StudentSchema, ValidationErrorSchema

MAX_REQUEST_BYTES = 4 * 1024

info = Info(
    title="API de Predição de Evasão Estudantil",
    version="1.0.0",
    description=(
        "Serve um modelo de classificação que estima, ao final do primeiro semestre, "
        "se um estudante de graduação tende a evadir ou a concluir o curso."
    ),
)


def validation_error_response(error):
    """Descreve os erros de validação sem devolver os valores recebidos na requisição."""
    details = error.errors(include_url=False, include_context=False, include_input=False)
    return make_response(jsonify(details), HTTPStatus.UNPROCESSABLE_ENTITY)


app = OpenAPI(
    __name__,
    info=info,
    validation_error_model=ValidationErrorSchema,
    validation_error_callback=validation_error_response,
)

# O payload de um estudante ocupa poucas centenas de bytes. Corpos acima do limite
# são recusados com status 413 antes do parse, o que também barra JSON com
# aninhamento profundo, capaz de esgotar a recursão do parser e causar erro 500
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

# O front-end é aberto como arquivo local, em origem distinta da API. A liberação
# vale para a demonstração local; em produção, as origens devem ser restringidas.
CORS(app)

predictor = DropoutPredictor.from_artifacts()

@app.errorhandler(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
def payload_too_large_response(_error):
    """Recusa corpos acima do limite com resposta JSON, como nos demais erros da API."""
    message = f"O corpo da requisição excede o limite de {MAX_REQUEST_BYTES // 1024} KiB."
    return make_response(jsonify({"error": message}), HTTPStatus.REQUEST_ENTITY_TOO_LARGE)


docs_tag = Tag(name="Documentação", description="Documentação interativa da API")
model_tag = Tag(name="Modelo", description="Informações do modelo e predição")


@app.get("/", tags=[docs_tag])
def home():
    """Redireciona para a documentação interativa da API."""
    return redirect("/openapi")


@app.get("/model", tags=[model_tag], responses={200: ModelInfoSchema})
def get_model_info():
    """Retorna a identificação do modelo em uso e o seu desempenho no conjunto de teste."""
    return ModelInfoSchema(**predictor.metadata).model_dump()


@app.post("/predict", tags=[model_tag], responses={200: PredictionSchema})
def predict(body: StudentSchema):
    """Prediz se o estudante tende a evadir ou a concluir o curso.

    Os dados são validados quanto ao tipo, ao intervalo e à consistência entre
    campos. Entradas inválidas resultam em resposta 422 com a descrição do erro,
    e corpos acima do limite de tamanho, em resposta 413.
    """
    student = body.model_dump()
    prediction, label, score = predictor.predict_student(student)
    factors = predictor.explain_student(student)
    return PredictionSchema(
        prediction=prediction,
        label=label,
        decision_score=score,
        top_factors=factors,
    ).model_dump()
