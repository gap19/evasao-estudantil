# Predição de evasão no ensino superior

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gap19/evasao-estudantil/blob/main/notebook/mvp_evasao_estudantil.ipynb)

Este projeto integra os conteúdos de Engenharia de Sistemas de Software Inteligentes, Desenvolvimento Full Stack Básico e Desenvolvimento de Software Seguro. O trabalho reúne um modelo de aprendizado de máquina clássico, voltado a estimar se um estudante de graduação tende a evadir ou a concluir o curso, e uma aplicação web que disponibiliza esse modelo para consulta.

**Autor:** Gabriel Aleixo Prata

## Visão geral

O problema foi formulado como uma tarefa de classificação binária para estudantes matriculados em disciplinas no primeiro semestre letivo. Com base em dez atributos conhecidos até o encerramento desse semestre (idade, notas de ingresso, situação financeira junto à instituição e desempenho acadêmico inicial), o classificador atribui o perfil à classe **Evasão** ou à classe **Conclusão**.

O repositório está organizado em três frentes:

1. **Notebook de aprendizado de máquina:** apresenta a leitura dos dados por URL, a verificação da qualidade cadastral, a divisão estratificada entre treino e teste, o reescalonamento seletivo das variáveis contínuas (`ColumnTransformer`), o treinamento com KNN, Árvore de Classificação, Naive Bayes e SVM, o ajuste de hiperparâmetros por validação cruzada, a avaliação global e por subgrupos no conjunto de teste, a exportação do modelo final e uma discussão sobre segurança e privacidade.
2. **Back-end:** API em Flask que verifica a integridade do arquivo do modelo antes de carregá-lo em memória e disponibiliza rotas de consulta e predição, com validação dos dados de entrada, cálculo dos principais fatores da decisão e documentação OpenAPI.
3. **Front-end:** página em HTML, CSS e JavaScript para preenchimento dos dados do estudante e visualização da classe estimada, da posição em relação à fronteira de decisão e das variáveis que mais pesaram no resultado.

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `notebook/mvp_evasao_estudantil.ipynb` | Notebook com o desenvolvimento e a avaliação do modelo |
| `data/students_dropout_academic_success.csv` | Base de dados original, lida pelo notebook por URL |
| `api/app.py` | Aplicação Flask e definição das rotas da API |
| `api/config.py` | Caminhos e parâmetros de integridade dos artefatos |
| `api/ml/` | Carga do modelo, predição e cálculo de métricas |
| `api/schemas/` | Esquemas de entrada e saída e regras de validação |
| `api/artifacts/` | Modelo exportado, metadados e conjunto de teste |
| `api/tests/` | Suíte de testes automatizados com PyTest |
| `front/` | Interface web (`index.html`, `styles.css`, `scripts.js`) |

## Notebook

O notebook pode ser aberto no Google Colab pelo botão no topo deste documento e executado do início ao fim sem configuração adicional. A base de dados é carregada por URL e todas as bibliotecas empregadas já estão disponíveis no ambiente padrão do Colab.

Caso se deseje gerar novamente o arquivo `.joblib` no Colab para substituir os artefatos locais da API, recomenda-se descomentar o comando `%pip install` indicado na primeira célula de código, de modo a alinhar as versões de `scikit-learn`, `numpy` e `scipy` às fixadas em `api/requirements.txt`.

Ao final da execução, o notebook grava três arquivos no diretório `artifacts/`: o modelo treinado (`dropout_model.joblib`), os metadados (`model_metadata.json`, com os resumos SHA-256 do modelo e do conjunto de teste) e a partição reservada para avaliação (`holdout_test.csv`). Os arquivos presentes em `api/artifacts/` foram produzidos por esse procedimento.

## Como executar a aplicação

A execução local requer Python 3.12.

### Back-end

```bash
cd api
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
flask run --port 5000
```

A API responde em `http://127.0.0.1:5000`, e a documentação interativa pode ser consultada em `http://127.0.0.1:5000/openapi`.

| Rota | Método | Descrição |
|---|---|---|
| `/predict` | POST | Recebe os dados de um estudante em JSON e retorna a classe predita |
| `/model` | GET | Retorna a identificação do modelo em uso e as métricas no conjunto de teste |
| `/` | GET | Redireciona para a documentação OpenAPI |

### Front-end

Com o back-end em execução, basta abrir o arquivo `front/index.html` no navegador (ou servi-lo por um servidor HTTP estático local). O formulário pode ser preenchido manualmente ou a partir de dois perfis de referência. Após o envio, a página mostra a classe estimada e, quando o modelo em uso é o SVM linear, exibe também a posição do estudante em relação à fronteira de decisão e os três atributos que mais deslocaram o escore.

## Teste automatizado do modelo

Os testes devem ser executados a partir do diretório `api`, com o ambiente virtual ativo:

```bash
cd api
pytest
```

O arquivo `tests/test_model_performance.py` carrega o modelo implantado e o avalia no conjunto de teste separado durante o treinamento. A execução falha se qualquer métrica ficar abaixo do patamar mínimo definido:

| Métrica (classe de evasão) | Mínimo exigido | Modelo atual |
|---|---|---|
| Acurácia | 0,85 | 0,879 |
| Precisão | 0,85 | 0,911 |
| Revocação | 0,70 | 0,762 |
| F1 | 0,78 | 0,830 |

Esses valores mínimos estabelecem uma margem de segurança abaixo das médias obtidas na validação cruzada de 10 partições (diferenças de 0,045 em acurácia e precisão, 0,124 em revocação e 0,078 em F1, o que corresponde a cerca de 0,03 a 0,06 abaixo do observado no conjunto de teste). Dessa forma, acomoda-se a variação amostral esperada sem aceitar classificadores pouco sensíveis ou imprecisos. Entre os quatro algoritmos ajustados no notebook, apenas o SVM linear (`F1 = 0,830`) e a Árvore de Classificação podada (`F1 = 0,821`) atendem simultaneamente aos quatro critérios, enquanto KNN (`revocação = 0,684`) e Naive Bayes (`F1 = 0,736`) são reprovados. O detalhamento dessa escolha consta na seção 10.4 do notebook.

Os demais testes conferem os resumos SHA-256 do modelo e do arquivo `holdout_test.csv`, verificam a correspondência entre as métricas recalculadas e os valores registrados em `model_metadata.json`, testam o bloqueio de arquivos adulterados, validam o uso de hash fixado por variável de ambiente, checam o aviso de divergência de versão do Scikit-Learn, atestam a soma das contribuições individuais do modelo linear e exercitam as rotas da API com entradas válidas e inválidas.

### Substituição do modelo

Para substituir o modelo em uso, copie os três arquivos gerados pelo notebook para `api/artifacts/` e execute `pytest` em seguida. Caso o novo candidato não alcance todos os pisos de desempenho, a suíte apontará a falha antes da implantação.

Como arquivos serializados com `joblib` não garantem compatibilidade entre versões distintas das bibliotecas científicas, a exportação deve ser feita com as mesmas versões de `scikit-learn`, `numpy` e `scipy` declaradas em `api/requirements.txt`.

## Resultados

O algoritmo selecionado foi o SVM com *kernel* linear, padronização dos atributos contínuos e pesos balanceados entre as classes, escolhido pelo maior F1 médio (0,858) na validação cruzada estratificada de 10 partições. No conjunto de teste independente, composto por 696 estudantes, o modelo identificou 76,2% dos casos reais de evasão, alcançando precisão de 91,1%, acurácia de 87,9% e F1 de 0,830. A discussão completa dos resultados e o exame por subgrupos encontram-se na seção 10 do notebook.

## Segurança e privacidade

A análise mais ampla sobre desenvolvimento seguro e proteção de dados está na seção 11 do notebook. Na implementação da aplicação, foram adotadas as seguintes medidas:

- **Minimização de dados:** o classificador utiliza dez atributos acadêmicos e financeiros e dispensa variáveis demográficas sensíveis, como gênero, estado civil e nacionalidade. Nenhum dado de identificação pessoal é solicitado no formulário.
- **Ausência de armazenamento:** as informações enviadas à API são processadas apenas em memória durante o cálculo da predição e não são gravadas em banco de dados. Em eventual uso produtivo, o servidor de aplicação e os proxies reversos também devem ser configurados para não registrar o corpo das requisições nos arquivos de log.
- **Validação rigorosa das entradas:** a API exige tipos estritos para números inteiros e decimais (recusando booleanos, textos, `NaN` e infinito), rejeita atributos extras e verifica tanto os limites das escalas do ensino superior português quanto a coerência lógica entre matrículas, avaliações, aprovações e média semestral.
- **Verificação de integridade do modelo:** antes de desserializar o arquivo `.joblib`, a API confere seu resumo SHA-256 e a versão do Scikit-Learn. Na execução local, a referência vem de `model_metadata.json`, o que evita falhas por corrupção acidental ou troca incompleta de arquivos. Para proteção contra alteração intencional em disco, o hash esperado pode ser fixado externamente na variável de ambiente `EXPECTED_MODEL_SHA256`.
- **Verificação automatizada antes da implantação:** a suíte de testes confere o resumo SHA-256 da base de teste e barra modelos com desempenho abaixo dos limites estabelecidos.

Esta aplicação foi concebida para execução local e demonstração acadêmica. A operação em ambiente institucional exigiria comunicação exclusiva por HTTPS, controle de autenticação e acesso, restrição das origens permitidas no CORS, limitação da taxa de requisições e supervisão humana com direito à revisão de decisões automatizadas, conforme previsto no art. 20 da Lei Geral de Proteção de Dados Pessoais (Lei nº 13.709/2018).

## Conjunto de dados

REALINHO, V.; MARTINS, M. V.; MACHADO, J.; BAPTISTA, L. *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, 2021. DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

A base original é distribuída sob a licença [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). O arquivo incluído em `data/` é uma cópia inalterada da publicação original.

## Vídeo de apresentação

O vídeo de apresentação da aplicação está disponível em: *link a ser inserido*.
