# Predição de evasão no ensino superior

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gap19/evasao-estudantil/blob/main/notebook/mvp_evasao_estudantil.ipynb)

Este projeto integra os conteúdos de Engenharia de Sistemas de Software Inteligentes, Desenvolvimento Full Stack Básico e Desenvolvimento de Software Seguro. O trabalho reúne um modelo de Machine Learning clássico, voltado a estimar se um estudante de graduação tende a evadir ou a concluir o curso, e uma aplicação web que disponibiliza esse modelo para consulta.

## Visão geral

O problema foi formulado como uma tarefa de classificação binária para estudantes matriculados em disciplinas no primeiro semestre letivo. Com base em dez *features* conhecidas até o encerramento desse semestre (idade, notas de ingresso, situação financeira junto à instituição e desempenho acadêmico inicial), o classificador atribui o perfil à classe **Evasão** ou à classe **Conclusão**.

O repositório está organizado em três frentes:

1. **Notebook de Machine Learning:** apresenta a leitura do dataset via URL, a verificação da qualidade cadastral, o *split* estratificado entre treino e *holdout*, o *feature scaling* seletivo das variáveis contínuas (`ColumnTransformer`), o treinamento com KNN, Decision Tree (Árvore de Classificação), Naive Bayes e SVM, o *tuning* de hiperparâmetros por validação cruzada (*cross-validation*), a avaliação global e por subgrupos no conjunto de *holdout*, a exportação do modelo final e uma discussão sobre segurança, privacidade e anonimização de dados.
2. **Back-end:** API REST em Flask que verifica a integridade do artefato do modelo antes de carregá-lo em memória e disponibiliza endpoints de consulta e predição, com validação de *inputs*, cálculo dos principais fatores da decisão e documentação OpenAPI.
3. **Front-end:** página em HTML, CSS e JavaScript para preenchimento dos dados do estudante e visualização da classe estimada, da posição em relação à fronteira de decisão e das *features* que mais pesaram no resultado.

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `notebook/mvp_evasao_estudantil.ipynb` | Notebook com o desenvolvimento e a avaliação do modelo |
| `data/students_dropout_academic_success.csv` | Dataset original, lido pelo notebook via URL |
| `api/app.py` | Aplicação Flask e definição dos endpoints da API |
| `api/config.py` | Caminhos e parâmetros de integridade dos artefatos |
| `api/ml/` | Carga do modelo, predição e cálculo de métricas |
| `api/schemas/` | Schemas de entrada e saída e regras de validação |
| `api/artifacts/` | Modelo exportado, metadados e conjunto de *holdout* |
| `api/tests/` | Suíte de testes automatizados com PyTest |
| `front/` | Interface web (`index.html`, `styles.css`, `scripts.js` e `favicon.svg`) |

## Notebook

O notebook pode ser aberto no Google Colab pelo botão no topo deste documento e executado do início ao fim sem configuração adicional. O dataset é carregado via URL e todas as bibliotecas empregadas já estão disponíveis no ambiente padrão do Colab.

Caso se deseje gerar novamente o arquivo `.joblib` no Colab para substituir os artefatos locais da API, recomenda-se descomentar o comando `%pip install` indicado na primeira célula de código, de modo a alinhar as versões de `scikit-learn`, `numpy` e `scipy` às fixadas em `api/requirements.txt`. Após essa instalação, é preciso reiniciar a sessão do Colab (menu *Ambiente de execução*, opção *Reiniciar sessão*) e executar o notebook novamente.

Ao final da execução, o notebook grava três arquivos no diretório `artifacts/`: o modelo treinado (`dropout_model.joblib`), os metadados (`model_metadata.json`, com os hashes SHA-256 do modelo e do conjunto de *holdout*) e o conjunto reservado para avaliação final (`holdout_test.csv`). Os arquivos presentes em `api/artifacts/` foram produzidos por esse procedimento.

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

| Endpoint | Método | Descrição |
|---|---|---|
| `/predict` | POST | Recebe o payload JSON de um estudante e retorna a classe predita |
| `/model` | GET | Retorna a identificação do modelo em uso e as métricas no conjunto de *holdout* |
| `/` | GET | Redireciona para a documentação OpenAPI |

### Front-end

Com o back-end em execução, basta abrir o arquivo `front/index.html` no navegador. Também é possível servi-lo por um servidor HTTP estático local, executando, a partir da raiz do repositório, o comando abaixo e acessando `http://127.0.0.1:8000`:

```bash
python -m http.server 8000 --directory front
```

A página consulta a API no endereço definido pela constante `API_URL` em `front/scripts.js` (`http://127.0.0.1:5000`). Se a porta 5000 estiver ocupada (no macOS, ela costuma ser usada pelo AirPlay Receiver), basta iniciar a API em outra porta e ajustar essa constante.

O formulário pode ser preenchido manualmente ou a partir de dois perfis de referência. Após o envio, a página mostra a classe estimada e, quando o modelo em uso é o SVM linear, exibe também a posição do estudante em relação à fronteira de decisão e as três *features* que mais deslocaram o *score*.

## Teste automatizado do modelo

Os testes devem ser executados a partir do diretório `api`, com o ambiente virtual ativo:

```bash
cd api
pytest
```

O arquivo `tests/test_model_performance.py` carrega o modelo em uso e o avalia no conjunto de *holdout* separado durante o treinamento. A execução falha se qualquer métrica ficar abaixo do *threshold* mínimo definido:

| Métrica (classe de evasão) | Mínimo exigido | Modelo atual |
|---|---|---|
| Acurácia | 0,85 | 0,879 |
| Precisão | 0,85 | 0,911 |
| *Recall* | 0,70 | 0,762 |
| F1-score | 0,78 | 0,830 |

Esses valores mínimos estabelecem uma margem de segurança abaixo das médias obtidas na validação cruzada de 10 *folds* (diferenças de 0,045 em acurácia e precisão, 0,124 em *recall* e 0,078 em F1-score, o que corresponde a cerca de 0,03 a 0,06 abaixo do observado no *holdout*). Dessa forma, acomoda-se a variação amostral esperada sem aceitar classificadores com baixo *recall* ou baixa precisão. Entre os quatro algoritmos otimizados no notebook, apenas o SVM linear (`f1 = 0,830`) e a Decision Tree podada (`f1 = 0,821`) atendem simultaneamente aos quatro critérios, enquanto KNN (`recall = 0,684`) e Naive Bayes (`f1 = 0,736`) são reprovados. O detalhamento dessa escolha consta na seção 10.4 do notebook.

Os demais testes comparam o hash SHA-256 do arquivo `holdout_test.csv` com o valor de referência fixado na própria suíte, verificam a correspondência entre as métricas recalculadas e os valores registrados em `model_metadata.json`, testam o bloqueio de modelos adulterados e de metadados incompletos ou incoerentes com o pipeline, validam o hash fixado (*hash pinning*) pela variável de ambiente `EXPECTED_MODEL_SHA256`, inclusive a rejeição de valores em formato inválido, checam o *warning* de divergência de versão do Scikit-Learn, atestam a soma das contribuições individuais do modelo linear e exercitam os endpoints da API com payloads válidos e inválidos, conferindo a regra de validação responsável por cada rejeição e a recusa de corpos acima do limite de tamanho.

### Substituição do modelo

Para substituir o modelo em uso, copie os três arquivos gerados pelo notebook para `api/artifacts/` e execute `pytest` em seguida. Caso o novo candidato não alcance todos os *thresholds* mínimos de desempenho, a suíte apontará a falha antes do deploy.

O conjunto de *holdout* funciona como referência fixa: o notebook o regenera de forma idêntica a cada execução (mesma *seed* e mesmo *split*), e a suíte rejeita qualquer arquivo diferente, de modo que um candidato não possa ser avaliado em um conjunto de teste mais favorável. Uma mudança deliberada no protocolo de avaliação exige atualizar o hash de referência em `tests/test_model_performance.py`.

Como arquivos serializados com `joblib` não garantem compatibilidade entre versões distintas das bibliotecas científicas, a exportação deve ser feita com as mesmas versões de `scikit-learn`, `numpy` e `scipy` declaradas em `api/requirements.txt`.

## Resultados

O algoritmo selecionado foi o SVM com *kernel* linear, padronização das *features* contínuas e pesos balanceados entre as classes (`class_weight="balanced"`), escolhido pelo maior F1-score médio (0,858) na validação cruzada estratificada de 10 *folds*. No conjunto de *holdout* independente, composto por 696 estudantes, o modelo identificou 76,2% dos casos reais de evasão (*recall*), alcançando precisão de 91,1%, acurácia de 87,9% e F1-score de 0,830. A discussão completa dos resultados e a análise por subgrupos encontram-se na seção 10 do notebook.

## Segurança e privacidade

A análise mais ampla sobre desenvolvimento seguro e proteção de dados está na seção 11 do notebook. Na implementação da aplicação, foram adotadas as seguintes medidas:

- **Anonimização dos dados de treinamento:** a seção 11.1 do notebook mede o risco de reidentificação no dataset. Mesmo sem nomes ou números de matrícula, 7,8% dos estudantes são únicos na combinação exata de curso, idade, gênero e nacionalidade, proporção que cai para 0,8% com a idade em faixas e a nacionalidade agrupada. Com base nessa medição, o notebook discute a supressão de identificadores, a pseudonimização, a generalização com *k*-anonimato e a privacidade diferencial em estatísticas publicadas, à luz da LGPD.
- **Minimização de dados:** o classificador utiliza dez *features* acadêmicas e financeiras e dispensa variáveis demográficas sensíveis, como gênero, estado civil e nacionalidade. Nenhum dado de identificação pessoal é solicitado no formulário.
- **Processamento *stateless* (sem persistência):** as informações enviadas à API são processadas apenas em memória durante a inferência e não são gravadas em banco de dados. Em eventual uso produtivo, o servidor de aplicação e os *reverse proxies* também devem ser configurados para não registrar o payload das requisições nos arquivos de log.
- **Validação rigorosa de *inputs*:** a API exige tipos estritos para inteiros e números de ponto flutuante (recusando booleanos, strings, `NaN` e infinito), rejeita campos extras e verifica tanto os limites das escalas do ensino superior português quanto a coerência lógica entre matrículas, avaliações, aprovações e média semestral. As respostas de erro (status 422) indicam o campo e a regra violada, sem devolver os valores enviados. Requisições com corpo acima de 4 KiB são recusadas com status 413 antes da leitura do JSON.
- **Verificação de integridade do modelo:** a API lê o arquivo `.joblib` uma única vez, confere o hash SHA-256 desses bytes e só então os desserializa, o que impede a troca do conteúdo entre a verificação e a carga. O hash precisa coincidir com o registrado em `model_metadata.json`, o que evita falhas por corrupção acidental ou troca incompleta de artefatos, e os metadados têm os campos obrigatórios verificados e são conferidos contra as *features* e as classes do pipeline. Para proteção contra alteração intencional em disco, o hash esperado pode ser fixado externamente na variável de ambiente `EXPECTED_MODEL_SHA256`; um valor em formato inválido impede a inicialização da API. A versão do Scikit-Learn também é verificada.
- **Verificação automatizada pré-deploy:** a suíte de testes exige que o conjunto de *holdout* seja o de referência, cujo hash está fixado na própria suíte, e barra modelos com desempenho abaixo dos *thresholds* estabelecidos. O arquivo `.gitattributes` impede que o Git converta as quebras de linha dos artefatos, o que alteraria seus hashes em clones feitos no Windows.

Esta aplicação foi concebida para execução local e demonstração acadêmica. A operação em ambiente institucional exigiria comunicação exclusiva sob HTTPS, controle de autenticação e acesso, restrição das origens permitidas no CORS, *rate limiting* e supervisão humana com direito à revisão de decisões automatizadas, conforme previsto no art. 20 da Lei Geral de Proteção de Dados Pessoais (Lei nº 13.709/2018).

## Dataset

REALINHO, V.; MARTINS, M. V.; MACHADO, J.; BAPTISTA, L. *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, 2021. DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

O dataset original é distribuído sob a licença [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). O arquivo incluído em `data/` é uma cópia inalterada da publicação original.

## Vídeo de apresentação

O vídeo de apresentação da aplicação está disponível no YouTube: [https://youtu.be/rJNKisbvoKI](https://youtu.be/rJNKisbvoKI).
