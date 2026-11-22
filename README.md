# Predição de evasão no ensino superior

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gap19/evasao-estudantil/blob/main/notebook/mvp_evasao_estudantil.ipynb)

MVP que integra os conteúdos de Engenharia de Sistemas de Software Inteligentes, Desenvolvimento Full Stack Básico e Desenvolvimento de Software Seguro. O trabalho compreende um modelo de aprendizado de máquina clássico, que estima se um estudante de graduação tende a evadir ou a concluir o curso, e uma aplicação full stack que serve esse modelo.

**Autor:** Gabriel Aleixo Prata

## Visão geral

O problema é tratado como classificação binária para estudantes efetivamente matriculados em disciplinas no primeiro semestre. A partir de dez atributos conhecidos até o final do primeiro semestre letivo (idade, notas de ingresso, situação financeira perante a instituição e desempenho no semestre), o modelo prediz a classe **Evasão** ou **Conclusão**.

O projeto é composto por três partes:

1. **Notebook de aprendizado de máquina:** documenta a carga dos dados por URL, o diagnóstico de qualidade cadastral, a separação estratificada entre treino e teste, a transformação seletiva dos dados contínuos (`ColumnTransformer`), a modelagem com KNN, Árvore de Classificação, Naive Bayes e SVM, a otimização de hiperparâmetros com validação cruzada, a avaliação global e por subgrupos no conjunto de teste, a exportação do modelo final e a reflexão sobre segurança e privacidade.
2. **Back-end:** API em Flask que confere a integridade do modelo exportado, carrega-o uma única vez e expõe a rota de predição com validação estrita de domínio, decomposição dos principais fatores da decisão e documentação OpenAPI.
3. **Front-end:** página em HTML, CSS e JavaScript na qual os dados do estudante são informados e o resultado da predição, a posição na fronteira de decisão e os principais fatores contribuintes são exibidos.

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

O notebook pode ser aberto diretamente no Google Colab pelo botão no início deste documento e executado do início ao fim, sem exigir configuração para reproduzir a análise e os experimentos: o conjunto de dados é carregado por URL e todas as bibliotecas utilizadas já estão pré-instaladas no ambiente padrão do Colab. Caso se deseje reexportar o arquivo `.joblib` no Colab para substituir os artefatos servidos pela API local, basta descomentar o comando `%pip install` indicado no topo da primeira célula de código para alinhar as versões de `scikit-learn`, `numpy` e `scipy` às fixadas em `api/requirements.txt`.

Ao final da execução, três arquivos são gravados no diretório `artifacts/`: o modelo (`dropout_model.joblib`), os metadados (`model_metadata.json`, incluindo os resumos SHA-256 do modelo e do *holdout*) e o conjunto de teste (`holdout_test.csv`). Os arquivos presentes em `api/artifacts/` foram gerados dessa forma.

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

Com o back-end em execução, basta abrir o arquivo `front/index.html` no navegador. O formulário pode ser preenchido manualmente ou com um dos dois perfis de exemplo. Após o envio, a página exibe a classe predita e, para o modelo SVM linear, a posição do estudante em relação à fronteira de decisão do classificador e os principais atributos que contribuíram para o escore.

## Teste automatizado do modelo

Os testes são executados a partir do diretório `api`, com o ambiente virtual ativado:

```bash
cd api
pytest
```

O arquivo `tests/test_model_performance.py` carrega o modelo implantado e o avalia no conjunto de teste reservado durante o treinamento. O teste falha se qualquer uma das métricas ficar abaixo do mínimo estabelecido:

| Métrica (classe de evasão) | Mínimo exigido | Modelo atual |
|---|---|---|
| Acurácia | 0,85 | 0,879 |
| Precisão | 0,85 | 0,911 |
| Revocação | 0,70 | 0,762 |
| F1 | 0,78 | 0,830 |

Os pisos estabelecem margens operacionais de segurança abaixo das médias da validação cruzada de 10 partições (folgas de 0,045 em acurácia e precisão, 0,124 em revocação e 0,078 em F1, correspondentes a cerca de 0,03 a 0,06 abaixo do *holdout*), acomodando a oscilação amostral entre partições sem admitir modelos pouco sensíveis ou imprecisos. Entre os quatro algoritmos otimizados no notebook, apenas o SVM linear (`F1 = 0,830`) e a Árvore de Classificação podada (`F1 = 0,821`) atendem simultaneamente aos quatro pisos, ao passo que KNN (`revocação = 0,684`) e Naive Bayes (`F1 = 0,736`) são reprovados. A justificativa completa encontra-se na seção 10.4 do notebook.

Os demais testes verificam a integridade SHA-256 do modelo e do arquivo `holdout_test.csv`, a consistência entre as métricas recalculadas e `holdout_metrics` nos metadados, a rejeição de modelo adulterado, o suporte a resumo SHA-256 fixado externamente, o alerta de divergência de versão do Scikit-Learn, a consistência aditiva das explicações individuais e o comportamento das rotas da API diante de entradas válidas e inválidas.

### Substituição do modelo

Para implantar um novo modelo, devem ser copiados para `api/artifacts/` os três arquivos gerados pelo notebook e, em seguida, executados os testes. Um modelo que não atenda aos requisitos de desempenho é reprovado pelo teste e não deve ser implantado.

O modelo deve ser serializado com as mesmas versões de `scikit-learn`, `numpy` e `scipy` fixadas em `api/requirements.txt`, pois binários `joblib` não têm compatibilidade garantida entre versões distintas. Se o ambiente do Colab utilizar outra versão, descomente a linha `%pip install` na primeira célula de código do notebook antes de executá-lo.

## Resultados

O modelo selecionado foi um SVM com *kernel* linear, atributos contínuos padronizados e ponderação balanceada de classes, escolhido pelo maior F1 médio (0,858) em validação cruzada estratificada com 10 partições. No conjunto de teste independente, com 696 estudantes, o modelo identificou 76,2% dos casos de evasão, com precisão de 91,1%, acurácia de 87,9% e F1 de 0,830. A análise completa dos resultados, da auditoria por subgrupos e dos pontos de atenção encontra-se na seção 10 do notebook.

## Segurança e privacidade

A reflexão sobre as boas práticas de desenvolvimento de software seguro aplicáveis ao problema encontra-se na seção 11 do notebook. As seguintes práticas foram adotadas na aplicação:

- **Minimização de dados:** o modelo utiliza dez atributos e dispensa dados sensíveis, como gênero, estado civil e nacionalidade, e nenhum dado que identifique o estudante é solicitado.
- **Ausência de persistência:** os dados recebidos são utilizados apenas em memória para o cálculo da predição e não são armazenados em banco de dados; em produção, servidores WSGI e proxies reversos também devem ser configurados para não registrar corpos JSON em *logs* HTTP.
- **Validação estrita das entradas:** a API valida tipos estritos em campos inteiros e decimais (rejeitando coerções de booleanos, textos, `NaN` e infinito), pisos empíricos e regulatórios combinados às escalas oficiais do ensino superior português e regras de consistência entre campos, além de rejeitar atributos não previstos.
- **Integridade do modelo:** o arquivo serializado só é carregado após a conferência do seu resumo SHA-256 e da versão do Scikit-Learn. A comparação com `model_metadata.json` protege contra corrupção acidental ou troca descoordenada de artefatos na execução local; já a proteção contra adulteração intencional em disco requer fixar o hash externamente na variável de ambiente `EXPECTED_MODEL_SHA256`.
- **Controle de qualidade na implantação:** o teste automatizado confere o resumo SHA-256 do conjunto de teste e impede a implantação de um modelo com desempenho inferior ao exigido.

A aplicação destina-se à execução local e à demonstração. O uso em produção exigiria, entre outras medidas, tráfego cifrado por HTTPS, autenticação e controle de acesso, restrição das origens CORS aceitas pela API, limitação de taxa (*rate limiting*) e garantia de supervisão humana e revisão de decisões automatizadas nos termos do **art. 20 da LGPD** (Lei nº 13.709/2018).

## Conjunto de dados

REALINHO, V.; MARTINS, M. V.; MACHADO, J.; BAPTISTA, L. *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository, 2021. DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89).

O conjunto de dados é distribuído sob a licença [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). O arquivo em `data/` é uma cópia sem modificações do arquivo original.

## Vídeo de apresentação

O vídeo de apresentação da aplicação está disponível em: *link a ser inserido*.
