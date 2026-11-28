"""
app.py - Dashboard LusoEnergia (Streamlit + Plotly).

Correr a partir da raiz do projeto, DEPOIS dos três notebooks (01 -> 02 -> 03):
    streamlit run app.py

Secções (enunciado, ponto 9):
    1. Visão geral e qualidade dos dados
    2. Padrões de consumo (sazonalidade com filtros + projeção PCA)
    3. Previsão do dia seguinte (Parte III)
    4. Monitorização (replay do fluxo + alarmes z-score com controlos)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.utils import carregar_dados, reindexar_minuto, tabela_lacunas, missing_por_dia, dias_validos
from src.fluxo import Welford, JanelaDeslizante, EWMA, AlarmeZ

RAIZ = Path(__file__).resolve().parent
TRATADO = RAIZ / "data" / "processed" / "consumo_tratado.csv"
OUT = RAIZ / "outputs"

AZUL, BORDO, CINZA, LARANJA = "#2a78d6", "#7b1e3a", "#c4c2ba", "#e07b24"
COR_EST = {"Inverno": "#2a78d6", "Primavera": "#008300", "Verão": "#eda100", "Outono": "#e34948"}
NOMES = {"Global_active_power": "Potência ativa (kW)", "Global_reactive_power": "Potência reativa (kVAr)",
         "Voltage": "Tensão (V)", "Global_intensity": "Intensidade (A)",
         "Sub_metering_1": "Cozinha, Sub 1 (Wh por minuto)", "Sub_metering_2": "Lavandaria + frigorífico, Sub 2 (Wh por minuto)",
         "Sub_metering_3": "Aquecedor de água + AC, Sub 3 (Wh por minuto)"}
DESVIO_MIN = 0.1                                    # kW, o mesmo do notebook da Parte IV

st.set_page_config(page_title="LusoEnergia — Consumo da habitação", layout="wide")


# ----------------------------------------------------------------------------------------------
# Dados (lidos uma vez e guardados em cache: mudar um controlo não volta a ler os ficheiros)
# ----------------------------------------------------------------------------------------------
@st.cache_data
def ler_bruto():
    return carregar_dados()                         # janela do grupo, sem tratamento (para a qualidade)


@st.cache_data
def ler_tratado():
    return pd.read_csv(TRATADO, index_col=0, parse_dates=True)


@st.cache_data
def energia_diaria():
    """kWh de cada dia; dias com menos de 80 % dos minutos ficam NaN (como nas Partes III e IV)."""
    p = ler_tratado()["Global_active_power"]
    kwh = p.resample("D").mean() * 24
    kwh[p.notna().resample("D").sum() < 0.8 * 1440] = np.nan
    return kwh


@st.cache_data
def qualidade():
    """Indicadores de qualidade da Parte I: calculados uma vez, não a cada visita à secção."""
    bruto = ler_bruto()
    frac_falta = reindexar_minuto(bruto)["Global_active_power"].isna().mean()
    return frac_falta, missing_por_dia(bruto), tabela_lacunas(bruto), len(dias_validos(bruto))


@st.cache_data
def media_15min():
    return ler_tratado()["Global_active_power"].resample("15min").mean().dropna()


@st.cache_data
def replay_completo():
    """Replay leitura a leitura (src/fluxo.py): média global, janela de 60 min e EWMA em cada minuto."""
    w, j, e = Welford(), JanelaDeslizante(60), EWMA(alpha=2 / 61)
    linhas = []
    for t, x in ler_tratado()["Global_active_power"].items():
        if np.isnan(x):
            continue
        w.atualizar(x); j.atualizar(t, x); e.atualizar(x)
        linhas.append((t, x, w.media, j.media, e.media))
    return pd.DataFrame(linhas, columns=["t", "kW", "welford", "janela_60min", "ewma"]).set_index("t")


@st.cache_data
def zscores(horas):
    """z de cada média de 15 min face à janela das `horas` anteriores (o z não depende do limiar)."""
    alarme = AlarmeZ(minutos=horas * 60, limiar=np.inf, min_leituras=horas * 2, desvio_min=DESVIO_MIN)
    z = {t: alarme.atualizar(t, x)[0] for t, x in media_15min().items()}
    return pd.Series(z).dropna()


def ler_output(nome, **kw):
    caminho = OUT / nome
    return pd.read_csv(caminho, **kw) if caminho.exists() else None


# ----------------------------------------------------------------------------------------------
# Navegação
# ----------------------------------------------------------------------------------------------
st.sidebar.title("LusoEnergia")
secao = st.sidebar.radio("Secção", ["1. Visão geral e qualidade", "2. Padrões de consumo",
                                    "3. Previsão", "4. Monitorização"])
st.sidebar.caption("Habitação em Sceaux (França), leituras ao minuto, maio de 2008 a outubro de 2009.")


# ----------------------------------------------------------------------------------------------
# 1. Visão geral e qualidade dos dados
# ----------------------------------------------------------------------------------------------
if secao.startswith("1"):
    st.header("Visão geral e qualidade dos dados")
    frac_falta, falta_dia, lacunas, n_validos = qualidade()

    c = st.columns(4)
    c[0].metric("Consumo médio diário", f"{energia_diaria().mean():.1f} kWh".replace(".", ","))
    c[1].metric("Minutos em falta", f"{100 * frac_falta:.2f} %".replace(".", ","))
    c[2].metric("Dias sem nenhuma leitura", int((falta_dia == 1).sum()))
    c[3].metric("Dias válidos para análise diária", n_validos)

    st.subheader("Minutos em falta por dia")
    fig = px.bar(x=falta_dia.index, y=100 * falta_dia.values, labels={"x": "", "y": "% de minutos em falta"},
                 color_discrete_sequence=[BORDO])
    st.plotly_chart(fig, width="stretch")

    st.subheader("Maiores lacunas")
    st.dataframe(lacunas.sort_values("minutos", ascending=False).head(10), hide_index=True)
    st.caption("Lacunas até 3 h foram interpoladas; as mais longas ficaram em falta e os dias afetados "
               "foram excluídos das análises diárias (Parte I).")


# ----------------------------------------------------------------------------------------------
# 2. Padrões de consumo
# ----------------------------------------------------------------------------------------------
elif secao.startswith("2"):
    st.header("Padrões de consumo")
    tratado = ler_tratado()

    c = st.columns(3)
    variavel = c[0].selectbox("Variável", list(NOMES), format_func=NOMES.get)
    gran = c[1].radio("Granularidade", ["Hora", "Dia", "Mês"], index=1, horizontal=True)
    datas = c[2].date_input("Intervalo de datas", (tratado.index.min().date(), tratado.index.max().date()),
                            min_value=tratado.index.min().date(), max_value=tratado.index.max().date())
    # A meio da escolha o Streamlit devolve só a data de início: usa-se o fim dos dados até escolherem a segunda
    ini, fim = datas if len(datas) == 2 else (datas[0], tratado.index.max().date())
    serie = tratado.loc[str(ini):str(fim), variavel].resample({"Hora": "h", "Dia": "D", "Mês": "MS"}[gran]).mean()
    fig = px.line(x=serie.index, y=serie.values, labels={"x": "", "y": f"{NOMES[variavel]}, média por {gran.lower()}"},
                  color_discrete_sequence=[AZUL])
    st.plotly_chart(fig, width="stretch")

    st.subheader("Perfis diários: projeção PCA")
    scores = ler_output("2_2_scores_projecoes.csv", parse_dates=["dia"])
    if scores is None:
        st.warning("Falta outputs/2_2_scores_projecoes.csv: corra primeiro o notebook das Partes I e II.")
    else:
        c = st.columns(2)
        eixo_y = c[0].radio("Eixo vertical", ["PC2", "PC3"], horizontal=True)
        cor = c[1].radio("Cor", ["estação", "tipo de dia"], horizontal=True)
        scores["dia_txt"] = scores["dia"].dt.strftime("%d/%m/%Y")
        scores["casa vazia"] = scores["ausencia"].map({True: "sim", False: "não"})
        fig = px.scatter(scores, x="PC1", y=eixo_y, color="estacao" if cor == "estação" else "tipo_dia",
                         symbol="casa vazia", color_discrete_map=COR_EST,
                         hover_data={"dia_txt": True, "tipo_dia": True, "estacao": True, "PC1": ":.2f", eixo_y: ":.2f"},
                         labels={"dia_txt": "dia", "tipo_dia": "tipo de dia", "estacao": "estação"})
        st.plotly_chart(fig, width="stretch")
        st.caption("Cada ponto é um dia. PC1 = quanto se consome no dia; PC2 = consumo de madrugada; "
                   "PC3 = padrão de dia útil (pico às 7h) contra fim de semana (consumo à tarde).")


# ----------------------------------------------------------------------------------------------
# 3. Previsão do dia seguinte
# ----------------------------------------------------------------------------------------------
elif secao.startswith("3"):
    st.header("Previsão do consumo do dia seguinte")
    prev = ler_output("3_previsoes.csv", parse_dates=["dia"])
    variaveis = ler_output("3_variaveis_selecionadas.csv")
    if prev is None:
        st.warning("Previsões ainda não disponíveis: corra primeiro o notebook da Parte III.")
    else:
        mae = lambda col: (prev[col] - prev["real"]).abs().mean()
        c = st.columns(3)
        c[0].metric("Erro médio do modelo", f"{mae('previsto'):.1f} kWh/dia".replace(".", ","))
        c[1].metric("Erro médio do baseline", f"{mae('baseline'):.1f} kWh/dia".replace(".", ","))
        c[2].metric("Melhoria face ao baseline", f"{100 * (1 - mae('previsto') / mae('baseline')):.0f} %")

        fig = go.Figure()
        fig.add_scatter(x=prev["dia"], y=prev["real"], name="real", line=dict(color=CINZA, width=1.5))
        fig.add_scatter(x=prev["dia"], y=prev["previsto"], name="previsto (variáveis selecionadas)",
                        line=dict(color=AZUL, width=2))
        fig.add_scatter(x=prev["dia"], y=prev["baseline"], name="baseline (mesmo dia da semana anterior)",
                        line=dict(color=LARANJA, width=1, dash="dot"))
        fig.update_layout(yaxis_title="Energia por dia (kWh)", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
        st.caption("Cada dia foi previsto por um modelo treinado só com dias anteriores (validação temporal).")

        st.subheader("Erro por período")
        periodo = st.radio("Agrupar por", ["mês", "fold da validação"], horizontal=True)
        grupo = prev["dia"].dt.to_period("M").astype(str) if periodo == "mês" else prev["fold"].astype(str)
        erro = pd.DataFrame({"modelo": (prev["previsto"] - prev["real"]).abs(),
                             "baseline": (prev["baseline"] - prev["real"]).abs()}).groupby(grupo.values).mean()
        fig = px.bar(erro, barmode="group", labels={"index": periodo, "value": "erro médio (kWh/dia)", "variable": ""},
                     color_discrete_map={"modelo": AZUL, "baseline": LARANJA})
        st.plotly_chart(fig, width="stretch")

        if variaveis is not None:
            st.subheader("Variáveis selecionadas na Parte III")
            st.dataframe(variaveis, hide_index=True)


# ----------------------------------------------------------------------------------------------
# 4. Monitorização
# ----------------------------------------------------------------------------------------------
else:
    st.header("Monitorização do fluxo")

    st.subheader("Alarmes de anomalia (z-score em médias de 15 min)")
    c = st.columns(2)
    horas = c[0].select_slider("Janela de comparação (horas)", [1, 3, 6, 12, 24, 48, 168], value=24)
    limiar = c[1].slider("Limiar do |z|", 2.0, 8.0, 5.0, 0.5)
    with st.spinner("A calcular os z-scores do fluxo..."):
        z = zscores(horas)
    alarmes = z[z.abs() > limiar]
    n_dias = media_15min().index.normalize().nunique()

    c = st.columns(3)
    c[0].metric("Alarmes no período todo", len(alarmes))
    c[1].metric("Alarmes por dia", f"{len(alarmes) / n_dias:.2f}".replace(".", ","))
    c[2].metric("Alarmes por mês", f"{30.4 * len(alarmes) / n_dias:.0f}")

    # Efeito do limiar na quantidade de alarmes, para a janela escolhida
    limiares = np.arange(2.0, 8.01, 0.5)
    efeito = pd.DataFrame({"limiar": limiares, "alarmes por mês": [30.4 * (z.abs() > l).sum() / n_dias for l in limiares]})
    fig = px.line(efeito, x="limiar", y="alarmes por mês", markers=True, color_discrete_sequence=[AZUL])
    fig.add_vline(x=limiar, line_dash="dot", line_color=BORDO)
    fig.update_layout(height=280, title=f"Alarmes por mês conforme o limiar (janela de {horas} h)")
    st.plotly_chart(fig, width="stretch")

    q15 = media_15min()
    datas = st.date_input("Período a mostrar", (pd.Timestamp("2008-08-01").date(), pd.Timestamp("2008-09-07").date()),
                          min_value=q15.index.min().date(), max_value=q15.index.max().date())
    ini, fim = datas if len(datas) == 2 else (datas[0], q15.index.max().date())
    q = q15.loc[str(ini):str(fim)]
    a = alarmes.loc[str(ini):str(fim)]
    fig = go.Figure()
    fig.add_scatter(x=q.index, y=q.values, name="média de 15 min", line=dict(color=CINZA, width=1))
    fig.add_scatter(x=a.index, y=q15.reindex(a.index), mode="markers", name="alarme",
                    marker=dict(color=BORDO, size=9), customdata=a.values,
                    hovertemplate="%{x}<br>%{y:.2f} kW<br>z = %{customdata:.1f}<extra></extra>")
    fig.update_layout(yaxis_title="Potência ativa (kW)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    avaliados = ler_output("4_2_alarmes_avaliados.csv")
    if avaliados is not None:
        with st.expander("Os 5 alarmes avaliados na Parte IV (janela de 24 h, limiar 4)"):
            st.dataframe(avaliados, hide_index=True)

    st.subheader("Replay do fluxo: média global (Welford), janela de 60 min e EWMA")
    dia = st.date_input("Dia", pd.Timestamp("2008-08-05").date(), key="dia_replay",
                        min_value=q15.index.min().date(), max_value=q15.index.max().date())
    with st.spinner("A processar o fluxo leitura a leitura (só na primeira vez)..."):
        r = replay_completo().loc[str(dia)]
    if r.empty:
        st.info("Não há leituras neste dia.")
    else:
        fig = go.Figure()
        fig.add_scatter(x=r.index, y=r["kW"], name="leitura ao minuto", line=dict(color=CINZA, width=1))
        fig.add_scatter(x=r.index, y=r["janela_60min"], name="janela de 60 min", line=dict(color=AZUL, width=2.5))
        fig.add_scatter(x=r.index, y=r["ewma"], name="EWMA", line=dict(color=BORDO, width=2.5))
        fig.add_scatter(x=r.index, y=r["welford"], name="média global (Welford)",
                        line=dict(color="#2b2b28", width=1, dash="dot"))
        fig.update_layout(yaxis_title="Potência ativa (kW)", legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")