# Predição de evasão no ensino superior

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gap19/evasao-estudantil/blob/main/notebook/mvp_evasao_estudantil.ipynb)

MVP que integra os conteúdos de Engenharia de Sistemas de Software Inteligentes, Desenvolvimento Full Stack Básico e Desenvolvimento de Software Seguro. O trabalho compreende um modelo de aprendizado de máquina clássico, que estima se um estudante de graduação tende a evadir ou a concluir o curso, e uma aplicação full stack que serve esse modelo.

**Autor:** Gabriel Aleixo Prata

## Visão geral

O problema é tratado como classificação binária. A partir de dez atributos conhecidos até o final do primeiro semestre letivo (idade, notas de ingresso, situação financeira perante a instituição e desempenho no semestre), o modelo prediz a classe **Evasão** ou **Conclusão**.

O projeto é composto por três partes:

1. **Notebook de aprendizado de máquina.** Documenta a carga dos dados, a análise exploratória, a separação entre treino e teste, a transformação dos dados, a modelagem com KNN, Árvore de Classificação, Naive Bayes e SVM, a otimização de hiperparâmetros, a avaliação dos modelos, a exportação do modelo final e uma reflexão sobre segurança e privacidade.
2. **Back-end.** API em Flask que carrega o modelo exportado e expõe uma rota de predição, com validação das entradas e documentação OpenAPI.
3. **Front-end.** Página em HTML, CSS e JavaScript na qual os dados do estudante são informados e a classe predita é exibida.

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `notebook/mvp_evasao_estudantil.ipynb` | Notebook com todo o processo de construção do modelo |
| `data/students_dropout_academic_success.csv` | Conjunto de dados original, lido pelo notebook por URL |
| `api/app.py` | Aplicação Flask e rotas da API |
| `api/config.py` | Caminhos dos artefatos do modelo |
| `api/ml/` | Carga do modelo, predição e cálculo de métricas |
| `api/schemas/` | Esquemas de entrada e saída, com as regras de validação |
| `api/artifacts/` | Modelo exportado, metadados e conjunto de teste |
| `api/tests/` | Testes automatizados com PyTest |
| `front/` | Interface web (`index.html`, `styles.css`, `scripts.js`) |

## Notebook

O notebook pode ser aberto diretamente no Google Colab pelo botão no início deste documento e executado do início ao fim, sem configuração. O conjunto de dados é carregado por URL, e todas as bibliotecas utilizadas fazem parte do ambiente padrão do Colab.

Ao final da execução, três arquivos são gravados no diretório `artifacts/`: o modelo (`dropout_model.joblib`), os metadados (`model_metadata.json`) e o conjunto de teste (`holdout_test.csv`). Os arquivos presentes em `api/artifacts/` foram gerados dessa forma.

## Como executar a aplicação

É necessário ter o Python 3.12 instalado.

### Back-end

```bash
cd api
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
flask run --port 5000
```

A API fica disponível em `http://127.0.0.1:5000`. A documentação interativa pode ser consultada em `http://127.0.0.1:5000/openapi`.

| Rota | Método | Descrição |
|---|---|---|
| `/predict` | POST | Recebe os dados de um estudante em JSON e devolve a classe predita |
| `/model` | GET | Devolve a identificação do modelo em uso e as suas métricas no conjunto de teste |
| `/` | GET | Redireciona para a documentação |

### Front-end

Com o back-end em execução, basta abrir o arquivo `front/index.html` no navegador. O formulário pode ser preenchido manualmente ou com um dos dois perfis de exemplo. Após o envio, a página exibe a classe predita e, para o modelo SVM, a posição do estudante em relação à fronteira de decisão do classificador.

## Teste automatizado do modelo

Os testes são executados a partir do diretório `api`, com o ambiente virtual ativado:

```bash
cd api
pytest
```

O arquivo `tests/test_model_performance.py` carrega o modelo implantado e o avalia no conjunto de teste reservado durante o treinamento. O teste falha se qualquer uma das métricas ficar abaixo do mínimo estabelecido:

| Métrica (classe de evasão) | Mínimo exigido | Modelo atual |
|---|---|---|
| Acurácia | 0,85 | 0,873 |
| Precisão | 0,85 | 0,910 |
| Revocação | 0,70 | 0,750 |
| F1 | 0,78 | 0,822 |

Os limites foram definidos a partir do desempenho estimado por validação cruzada, com margem compatível com a variação observada entre partições. A justificativa completa encontra-se na seção 10.3 do notebook.

Os demais testes verificam a carga do modelo, incluindo a rejeição de um arquivo adulterado, e o comportamento das rotas da API diante de entradas válidas e inválidas.

### Substituição do modelo

Para implantar um novo modelo, devem ser copiados para `api/artifacts/` os três arquivos gerados pelo notebook e, em seguida, executados os testes. Um modelo que não atenda aos requisitos de desempenho é reprovado pelo teste e não deve ser implantado.

O modelo deve ser gerado com a mesma versão do Scikit-Learn indicada em `api/requirements.txt`, pois arquivos serializados não são garantidamente compatíveis entre versões. Se o ambiente do Colab utilizar outra versão, é preciso instalar a versão indicada antes de executar o notebook.

## Resultados

O modelo selecionado foi um SVM com *kernel* linear, escolhido pelo maior F1 médio em validação cruzada estratificada com 10 partições. No conjunto de teste, com 726 estudantes, o modelo identificou 75% dos casos de evasão, com precisão de 91% e acurácia de 87%. A análise completa dos resultados e dos pontos de atenção encontra-se na seção 10 do notebook.

## Segurança e privacidade

A reflexão sobre as boas práticas de desenvolvimento de software seguro aplicáveis ao problema encontra-se na seção 11 do notebook. As seguintes práticas foram adotadas na aplicação:

- **Minimização de dados.** O modelo utiliza dez atributos e dispensa dados sensíveis, como gênero, estado civil e nacionalidade. Nenhum dado que identifique o estudante é solicitado.
- **Ausência de persistência.** Os dados recebidos são utilizados apenas para o cálculo da predição e não são armazenados.
- **Validação das entradas.** A API valida o tipo, o intervalo e a consistência dos campos, e rejeita campos não previstos.
- **Integridade do modelo.** O arquivo do modelo só é carregado após a conferência do seu resumo SHA-256 com o valor registrado nos metadados.
- **Controle de qualidade na implantação.** O teste automatizado impede a implantação de um modelo com desempenho inferior ao exigido.

A aplicação destina-se à execução local e à demonstração. O uso em produção exigiria, entre outras medidas, tráfego cifrado por HTTPS, autenticação e controle de acesso, e restrição das origens aceitas pela API.

## Conjunto de dados

REALINHO, V.; MARTINS, M. V.; MACHADO, J.; BAPTISTA, L. *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, 2021. DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

O conjunto de dados é distribuído sob a licença [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). O arquivo em `data/` é uma cópia sem modificações do arquivo original.

## Vídeo de apresentação

O vídeo de apresentação da aplicação está disponível em: *link a ser inserido*.
