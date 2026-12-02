# LusoEnergia: análise integral do consumo elétrico de uma habitação

Projeto final da Unidade Curricular de **Análise de Dados**. O projeto segue os dados de uma habitação desde as leituras brutas, ao minuto, até à monitorização em tempo real. Em quatro partes, responde a três perguntas da LusoEnergia:

1. **Compreender**: quanto, quando e como se consome?
2. **Antecipar**: quanto se vai consumir amanhã, e que variáveis vale a pena medir para o prever?
3. **Monitorizar**: como acompanhar o consumo leitura a leitura e avisar quando algo foge do normal?

Os resultados estão também num **dashboard interativo** (Streamlit).

---

## Índice

- [Dados](#dados)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Instalação](#instalação)
- [Como reproduzir os resultados](#como-reproduzir-os-resultados)
- [O que faz cada notebook](#o-que-faz-cada-notebook)
- [Módulos reutilizáveis (`src/`)](#módulos-reutilizáveis-src)
- [Dashboard](#dashboard)
- [Decisões metodológicas](#decisões-metodológicas)
- [Reprodutibilidade](#reprodutibilidade)
- [Principais resultados](#principais-resultados)
- [Pergunta livre](#pergunta-livre)
- [Uso de IA generativa](#uso-de-ia-generativa)
- [Autores](#autores)

---

## Dados

| Fonte | Ficheiro | Descrição |
|---|---|---|
| [UCI: *Individual household electric power consumption*](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) | `data/consumption.csv` | Leituras ao minuto de uma habitação em Sceaux (França): potência ativa e reativa, tensão, intensidade e três submedições (cozinha; lavandaria e frigorífico; aquecedor de água e ar condicionado). |
| [Open-Meteo: Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | `data/sceaux_temp_horaria_2008_2009.csv` | Temperatura horária a 2 m em Sceaux (48,778 N; 2,290 E), em hora local. Usada como variável externa nas Partes III e IV. |

**Janela de análise do grupo:** de **1 de maio de 2008** a **31 de outubro de 2009** (18 meses). Foi sorteada com a seed do grupo (`107335`), como indica o enunciado. O script está em `preparar_dataset.py`.

O ficheiro `data/consumption.csv` contém os **dados brutos da janela, sem alterações**: o separador é `;` e os valores em falta vêm marcados com `?`. Todo o tratamento acontece nos notebooks, e o resultado é gravado à parte, em `data/processed/`.

> O ficheiro original da UCI (`household_power_consumption.txt`, cerca de 130 MB) não vem no repositório. Só é preciso para voltar a gerar `data/consumption.csv` com `preparar_dataset.py`.

---

## Estrutura do repositório

```
LusoEnergy_Project/
├── 01_partes_I_II.ipynb           # Parte I (fundação) + Parte II (visualização, PCA, t-SNE)
├── 02_parte_III.ipynb             # Parte III (previsão do dia seguinte e seleção de variáveis)
├── 03_parte_IV.ipynb              # Parte IV (fluxo em tempo real, drift e alarmes)
├── 04_pergunta_livre.ipynb        # Pergunta livre
├── 05_relatorio.ipynb             # Pergunta livre
├── app.py                         # Dashboard Streamlit
├── preparar_dataset.py            # Sorteio da janela (seed do grupo) e extração do CSV
├── temperatura.py                 # Descarga da temperatura horária (Open-Meteo)
├── requirements.txt               # Bibliotecas e versões
├── README.md
│
├── src/
│   ├── utils.py                   # Carregamento, validação, missing, agregação diária, figuras
│   └── fluxo.py                   # Estatísticas em fluxo (Welford, janela, EWMA, alarmes, ...)
│   └── temperatura.py             # Temperatura horária de Sceaux (Open-Meteo)
│
├── data/
│   ├── consumption.csv            # Dados brutos da janela (não alterados)
│   ├── sceaux_temp_horaria_2008_2009.csv
│   ├── processed/
│   │   └── consumo_tratado.csv    # Gerado na Parte I: dados ao minuto já tratados
│   └── vars_candidatas/
│       └── consumption_varselect.csv   # Gerado na Parte III: variáveis candidatas por dia
│
├── outputs/                       # Tabelas geradas pelos notebooks (usadas pelo dashboard)
│   ├── 2_2_scores_projecoes.csv   # PCA e t-SNE de cada dia
│   ├── 2_2_loadings.csv
│   ├── 2_2_variancia.csv
│   ├── 3_previsoes.csv            # Previsões fora da amostra, dia a dia
│   ├── 3_variaveis_selecionadas.csv
│   ├── 4_2_alarmes_avaliados.csv
│   ├── 4_2_energia_diaria.csv
│   └── 4_2_residuos.csv
│   └── previsoes.csv
│
└── figures/                       # Figuras gravadas pelos notebooks
    ├── parte_I/
    ├── parte_II/
    └── parte_IV/
```

As pastas `data/processed/`, `data/vars_candidatas/`, `outputs/` e `figures/` são **geradas** pelos notebooks. Se não existirem, são criadas automaticamente.

---

## Instalação

**Requisitos:** Python 3.12 ou superior.

```bash
# 1. Criar e ativar um ambiente virtual
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows

# 2. Instalar as dependências (versões fixas)
pip install -r requirements.txt
```

**Bibliotecas principais:**
- `pandas` e `numpy` para os dados;
- `matplotlib` para as figuras dos notebooks;
- `scipy` e `scikit-learn` para a estatística, a PCA, o t-SNE e os modelos;
- `holidays` para os feriados franceses;
- `river` para o ADWIN;
- `requests` para a temperatura;
- `streamlit` e `plotly` para o dashboard;
- `jupyter` para correr os notebooks.

---

## Como reproduzir os resultados

Os notebooks dependem uns dos outros, por isso **têm de ser corridos por esta ordem**, a partir da raiz do projeto, cada um com **Kernel → Restart & Run All**:

| Passo | Ficheiro | Precisa de | Gera |
|:---:|---|---|---|
| 1 | `01_parteI_II.ipynb` | `data/consumption.csv` | `data/processed/consumo_tratado.csv`, `outputs/2_2_*.csv`, `figures/parte_I/`, `figures/parte_II/` |
| 2 | `02_parteIII.ipynb` | `consumo_tratado.csv` + temperatura | `data/vars_candidatas/`, `outputs/3_*.csv` |
| 3 | `03_parte_IV.ipynb` | `consumo_tratado.csv` + temperatura | `outputs/4_2_*.csv`, `figures/parte_IV/` |
| 4 | `04_pergunta_livre.ipynb` | outputs dos passos anteriores | resposta à pergunta livre |
| 5 | `app.py` | todos os ficheiros acima | dashboard no browser |

Para abrir o dashboard:

```bash
streamlit run app.py
# no Windows, se o comando não for reconhecido:
python -m streamlit run app.py
```

O dashboard abre em `http://localhost:8501`. Na primeira abertura de cada página os dados são calculados e guardados em cache, por isso a página pode demorar alguns segundos. Depois, mudar um filtro ou um controlo é imediato.

**Passos opcionais** (os ficheiros que geram já vêm no repositório):

```bash
python preparar_dataset.py   # precisa de household_power_consumption.txt na raiz
python temperatura.py        # precisa de ligação à internet
```

---

## O que faz cada notebook

### `01_parteI_II.ipynb`: Fundação e compreensão

**Parte I: fundação**
- **Leitura e tipagem:** os dados são lidos com tipos justificados e validados (datas, `float`, valores em falta marcados com `?`), e as unidades são confirmadas (kW, kVAr, V, A, Wh).
- **Valores em falta:** os minutos em falta são auditados, com tabela de lacunas, distribuição por dia e episódios longos. Depois são tratados:
  - lacunas até 3 h são **interpoladas**;
  - lacunas mais longas ficam por preencher;
  - os dias sem dados suficientes **ficam de fora** das análises diárias.
- **Sumário estatístico e outliers:** o sumário usa estatísticas robustas (mediana, MAD escalado, assimetria, curtose). Os valores extremos são analisados por mês e hora, para distinguir picos plausíveis de erros.

**Parte II: compreensão**
- **2.1 Visualização e diagnóstico:**
  - consumo diário ao longo do tempo;
  - perfil horário por estação do ano;
  - energia média por mês e por dia da semana;
  - submedições.
- **2.2 Redução de dimensão:**
  - cada dia é descrito pelo seu perfil de 24 horas;
  - a **PCA** é feita sobre esses perfis estandardizados; o número de componentes é escolhido pelo método do cotovelo, e cada componente é interpretada em linguagem de consumo;
  - os dias são projetados por estação e por tipo de dia;
  - a projeção é comparada com o **t-SNE** (perplexidades 10, 30 e 60), discutindo o que este mostra e o que esconde.

### `02_parteIII.ipynb`: Previsão do consumo do dia seguinte

- **Alvo:** o consumo total do dia seguinte, em kWh, calculado com `src.utils.energia_diaria`.
- **21 variáveis candidatas**, todas calculadas **só com informação anterior ao dia a prever**:
  - consumos dos dias anteriores (1, 2 e 7 dias antes);
  - médias móveis;
  - calendário (dia da semana, mês, feriados franceses);
  - submedições;
  - temperatura.
- **Teste automático de fuga de informação.**
- **Seleção de variáveis com três abordagens:**
  - *filter* (informação mútua, com `SelectKBest`);
  - *wrapper* (RFE com `Ridge`);
  - *embedded* (`LassoCV`);
  - a estabilidade de cada abordagem é medida entre períodos com o índice de Jaccard.
- **Validação temporal** com `TimeSeriesSplit`, e não com `KFold`. O `KFold` baralha os dias e usaria o futuro para prever o passado.
- **Comparação final**, com o mesmo modelo: todas as variáveis vs as selecionadas vs uma previsão ingénua (o consumo do mesmo dia da semana anterior).

### `03_parte_IV.ipynb`: Monitorização em tempo real

- **4.1 Replay do fluxo:** os dados são lidos leitura a leitura, como se chegassem em tempo real. São comparadas três formas de acompanhar o consumo:
  - média global (algoritmo de Welford);
  - janela deslizante de 60 minutos;
  - EWMA.
- **4.2 Drift e anomalias:**
  - **ADWIN** sobre médias de 15 minutos e sobre a energia diária;
  - separação entre mudanças **sazonais** e **estruturais**, de duas formas: comparando com o ano anterior, e descontando a temperatura com uma regressão atualizada a cada dia;
  - **alarmes z-score** sobre médias de 15 minutos, com escolha da janela e do limiar;
  - avaliação de casos concretos e uma **recomendação para a sala de controlo**.

### `04_pergunta_livre.ipynb`: Pergunta livre

Ver a secção [Pergunta livre](#pergunta-livre).

---

## Módulos reutilizáveis (`src/`)

As funções usadas em mais do que um sítio estão em `src/`. Assim, todo o projeto usa as mesmas definições, por exemplo de "dia válido" e de "consumo do dia".

### `src/utils.py`

| Função | O que faz | Onde é usada |
|---|---|---|
| `carregar_dados` | Lê `consumption.csv` com tipos corretos e índice temporal | Parte I |
| `validar_dados` | Verifica tipos, intervalos plausíveis e duplicados | Parte I |
| `reindexar_minuto` | Cria uma grelha completa, minuto a minuto, para tornar visíveis os minutos em falta | Parte I |
| `tabela_lacunas` | Lista as lacunas (início, fim, duração) | Parte I |
| `missing_por_dia` | Fração de minutos em falta em cada dia | Parte I |
| `tratar_missing` | Interpola lacunas até 3 h e deixa as restantes em falta | Parte I |
| `dias_validos` | Dias com dados suficientes para as análises diárias | Partes I e II |
| `energia_diaria` | Converte os dados tratados ao minuto em kWh por dia; os dias com menos de 80 % dos minutos ficam em falta | Parte III, dashboard |
| `guardar_figura` | Grava as figuras em `figures/<parte>/` com nome e resolução consistentes | Partes I, II e IV |

### `src/fluxo.py`

Estatísticas **incrementais**: cada leitura nova é processada uma vez, sem guardar o histórico todo.

| Classe | O que faz | Onde é usada |
|---|---|---|
| `Welford` | Média e desvio-padrão de todas as leituras, numericamente estáveis | Parte IV, dashboard |
| `JanelaDeslizante` | Média e desvio dos últimos *N* minutos (janela temporal) | Parte IV, dashboard |
| `EWMA` | Média móvel exponencial | Parte IV, dashboard |
| `AlarmeZ` | z-score de cada valor face à janela anterior, com limiar de alarme | Parte IV, dashboard |
| `Agregador` | Agrega o fluxo em períodos fechados (15 min, 1 dia) | Parte IV |
| `RegressaoOnline` | Regressão linear consumo–temperatura atualizada a cada dia | Parte IV |

---

## Dashboard

`app.py` reúne os resultados num site com quatro secções, mais uma página inicial:

| Secção | Conteúdo |
|---|---|
| **Início** | As principais descobertas em números e atalhos para cada secção |
| **Visão geral** | Consumo médio diário, dia de maior consumo, dias com dados completos e calendário do consumo |
| **Padrões** | Evolução no tempo, com filtros de variável, granularidade e datas; semana típica hora a hora; mapa dos dias (PCA), com o perfil de 24 h do dia em que se clica |
| **Previsão** | Previsão vs real vs previsão ingénua, erro por mês e por período de validação, variáveis que explicam o consumo |
| **Monitorização** | Alarmes com janela e limiar ajustáveis, efeito do limiar, calendário de alarmes, detalhe de um dia e replay do fluxo minuto a minuto |

O dashboard **não treina modelos nem repete as análises pesadas**. Lê os ficheiros de `data/processed/` e `outputs/` e reutiliza as funções de `src/`, por isso os números coincidem com os dos notebooks.

---

## Decisões metodológicas

| Decisão | Justificação |
|---|---|
| Interpolar apenas lacunas **até 3 horas** | Em lacunas curtas, a interpolação é plausível. Em lacunas longas, inventaria um dia inteiro de consumo. |
| **Consumo do dia = média da potência ativa (kW) × 24 h** | Dá a energia do dia em kWh, sem depender de quantos minutos faltam. Nas submedições, a conversão é de Wh por minuto para kWh por dia. |
| Um dia só conta se tiver **pelo menos 80 % dos minutos** | Evita que um dia com metade das leituras pareça um dia de pouco consumo. Ficam 545 dias válidos em 549. |
| O ficheiro tratado fica **ao minuto** | A Parte IV e o dashboard precisam da resolução ao minuto. A Parte III agrega em dias quando lê os dados. |
| **`TimeSeriesSplit`** em vez de `KFold` | Cada período de teste é previsto só com dias anteriores, como aconteceria na prática. |
| Alarmes sobre **médias de 15 minutos** | Ao minuto, ligar um aparelho gera dezenas de alarmes por dia. A média de 15 minutos guarda as mudanças que duram e ignora os picos isolados. |
| ADWIN com `clock = 1` | Com o valor por omissão (32), o teste só corre a cada 32 valores, e as deteções aparecem sempre às mesmas horas. |

---

## Reprodutibilidade

- **Dados brutos intocados:** `data/consumption.csv` nunca é reescrito. O tratamento é gravado em `data/processed/`.
- **Seeds fixas** em tudo o que é aleatório:

| Onde | Seed |
|---|---|
| Sorteio da janela de 18 meses (`preparar_dataset.py`) | `107335` (soma dos números de aluno) |
| t-SNE (Parte II) | `42` |
| Informação mútua e modelos (Parte III) | `42` |

- **Versões fixas** em `requirements.txt`.
- **Caminhos relativos** à raiz do projeto, que funcionam em Windows, macOS e Linux.
- **Teste final:** cada notebook corre do início ao fim com *Restart & Run All*, pela ordem indicada acima.

---

## Principais resultados

| | Resultado |
|---|---|
| **Qualidade dos dados** | Faltam 0,56 % dos minutos, quase sempre em lacunas de 1 ou 2 minutos. Há 545 dias válidos em 549. |
| **Consumo médio** | 24,2 kWh por dia |
| **Sazonalidade** | O verão consome cerca de **41 % menos** do que o inverno (18,5 contra 31,5 kWh/dia). Cada grau a menos acrescenta cerca de 0,8 kWh/dia. |
| **Fim de semana** | Consome-se cerca de **20 % mais** do que nos dias úteis (28,6 contra 23,8 kWh/dia). |
| **Casa vazia** | De 6 a 30 de agosto de 2008, o consumo cai para 4,8 kWh/dia e a cozinha fica a zero: muito provavelmente férias. |
| **Padrões diários (PCA)** | Três eixos resumem o dia: o nível de consumo, o consumo de madrugada face aos picos da manhã e da noite, e a rotina de dia útil face à de fim de semana. |
| **Previsão do dia seguinte** | Erro médio de **5,2 kWh/dia** com 10 variáveis, contra 6,2 da previsão ingénua (cerca de 17 % melhor) e 8,5 com todas as variáveis. Chegam o consumo dos dias anteriores, a temperatura e o calendário. |
| **Monitorização** | Com médias de 15 min, janela de 24 h e limiar 5, há **cerca de 7 alarmes por mês**. As ausências e as mudanças de estação ficam para o ADWIN sobre a energia diária. |

---

## Pergunta livre

**É possível detetar automaticamente, e com que fiabilidade, os períodos em que a casa está vazia?**

**Porque interessa à LusoEnergia:**
- uma ausência prolongada muda o consumo esperado e enviesa a previsão (é o maior erro da Parte III);
- pode justificar um aviso ao cliente;
- deve ser separada de uma mudança estrutural de comportamento.

A resposta está em `04_pergunta_livre.ipynb` e no relatório.

---

## Uso de IA generativa

Foi usada IA generativa como assistente. Todo o código foi revisto e é explicável pelos membros do grupo.

---

## Autores

| Nome | Número | GitHub |
|---|---|---|
| Adriana Abreu | 53672 | [@adriana1005](https://github.com/adriana1005) |
| Leonor Rebola | 56663 | [@leonorrebola9](https://github.com/leonorrebola9) |