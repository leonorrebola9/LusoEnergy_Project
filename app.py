"""
app.py - Dashboard LusoEnergia (Streamlit + Plotly).

Correr a partir da raiz do projeto, DEPOIS dos três notebooks (01 -> 02 -> 03):
    streamlit run app.py

Secções (enunciado, ponto 9):
    1. Visão geral e qualidade dos dados
    2. Padrões de consumo (sazonalidade com filtros + projeção PCA)
    3. Previsão do dia seguinte (Parte III)
    4. Monitorização (replay do fluxo + alarmes z-score com controlos)

python -m streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.utils import carregar_dados, reindexar_minuto, tabela_lacunas, missing_por_dia, dias_validos
from src.fluxo import Welford, JanelaDeslizante, EWMA, AlarmeZ

RAIZ = Path(__file__).resolve().parent
TRATADO = RAIZ / "data" / "processed" / "consumo_tratado.csv"
OUT = RAIZ / "outputs"

AZUL, VERMELHO, CINZA, LARANJA, TINTA = "#7c3aed", "#e0367a", "#c4bdd3", "#f59e0b", "#1e1530"   # AZUL = roxo principal
BORDO = VERMELHO                                    # alarmes e EWMA
COR_EST = {"Inverno": "#4f6bed", "Primavera": "#008a17", "Verão": "#f2a600", "Outono": "#f47230"}
AZUIS = ["#f3eefe", "#dcccfb", "#c0a5f7", "#a07cf1", "#7c3aed", "#5b21b6", "#3b0f7a"]   # escala de roxos
NOMES = {"Global_active_power": "Potência ativa (kW)", "Global_reactive_power": "Potência reativa (kVAr)",
         "Voltage": "Tensão (V)", "Global_intensity": "Intensidade (A)",
         "Sub_metering_1": "Cozinha, Sub 1 (Wh por minuto)", "Sub_metering_2": "Lavandaria + frigorífico, Sub 2 (Wh por minuto)",
         "Sub_metering_3": "Aquecedor de água + AC, Sub 3 (Wh por minuto)"}
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
DESVIO_MIN = 0.1                                    # kW, o mesmo do notebook da Parte IV

st.set_page_config(page_title="LusoEnergia — Consumo da habitação", page_icon="⚡", layout="wide")

# Aspeto comum a todos os gráficos (fundo limpo, grelha discreta, tooltip branco)
pio.templates["luso"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=TINTA),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[AZUL, LARANJA, "#14b8a6", "#e0367a", "#a78bfa", "#4f6bed", "#3b0f7a", "#84cc16"],
    xaxis=dict(showgrid=False, linecolor="#ddd6ee", ticks="outside", tickcolor="#ddd6ee", zeroline=False,
               tickformatstops=[dict(dtickrange=[None, 86400000], value="%Hh%M"),        # datas em formato PT
                                dict(dtickrange=[86400000, "M1"], value="%d/%m"),
                                dict(dtickrange=["M1", None], value="%m/%Y")]),
    yaxis=dict(gridcolor="#f0ebfa", zeroline=False, linecolor="rgba(0,0,0,0)"),
    margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
    hoverlabel=dict(bgcolor="white", bordercolor="#ddd6ee", font=dict(color=TINTA)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    title=dict(font=dict(size=15), x=0, xanchor="left")))
pio.templates.default = "plotly_white+luso"
px.defaults.template = "plotly_white+luso"

st.markdown("""
<style>
.block-container {padding-top: 3.5rem; max-width: 1300px;}
h2, h3 {font-weight: 650; letter-spacing: -0.01em;}
[data-testid="stMetric"] {background: #f7f3ff; border: 1px solid #e9e0fc; border-left: 4px solid #7c3aed; border-radius: 12px; padding: 14px 18px;}
[data-testid="stMetricLabel"] p {color: #6b5b8a; font-size: 0.85rem;}
[data-testid="stMetricValue"] {font-weight: 650; color: #3b0f7a;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #f3edff 0%, #faf7ff 100%);}
h2, h3 {color: #3b0f7a;}
.hero {background: linear-gradient(120deg, #3b0f7a 0%, #7c3aed 60%, #a78bfa 100%); box-shadow: 0 6px 18px rgba(124,58,237,0.25); color: white;
       border-radius: 14px; padding: 20px 26px; margin-bottom: 1.2rem;}
.hero h1 {color: white; font-size: 1.6rem; margin: 0; padding: 0;}
.hero p {color: #ede5ff; margin: 4px 0 0 0;}
</style>""", unsafe_allow_html=True)


def cabecalho(titulo, texto):
    st.markdown(f'<div class="hero"><h1>{titulo}</h1><p>{texto}</p></div>', unsafe_allow_html=True)


def mostrar(fig, altura=None):
    if altura:
        fig.update_layout(height=altura)
    fig.update_xaxes(tickformatstops=[dict(dtickrange=[None, 86400000], value="%Hh%M"),   # datas à portuguesa
                                      dict(dtickrange=[86400000, "M1"], value="%d/%m"),
                                      dict(dtickrange=["M1", None], value="%m/%Y")])
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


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
st.sidebar.markdown("## ⚡ LusoEnergia")
secao = st.sidebar.radio("Secção", ["1. Visão geral e qualidade", "2. Padrões de consumo",
                                    "3. Previsão", "4. Monitorização"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Habitação em Sceaux (França), leituras ao minuto, maio de 2008 a outubro de 2009.")


# ----------------------------------------------------------------------------------------------
# 1. Visão geral e qualidade dos dados
# ----------------------------------------------------------------------------------------------
if secao.startswith("1"):
    cabecalho("Visão geral e qualidade dos dados", "Quanto se consome e quão completos estão os dados.")
    bruto = ler_bruto()
    grelha = reindexar_minuto(bruto)
    falta_dia = missing_por_dia(bruto)
    lacunas = tabela_lacunas(bruto)
    validos = dias_validos(bruto)
    kwh = energia_diaria()

    c = st.columns(4)
    c[0].metric("Consumo médio diário", f"{kwh.mean():.1f} kWh".replace(".", ","), border=True)
    c[1].metric("Minutos em falta", f"{100 * grelha['Global_active_power'].isna().mean():.2f} %".replace(".", ","),
                border=True)
    c[2].metric("Dias sem nenhuma leitura", int((falta_dia == 1).sum()), border=True)
    c[3].metric(f"Dias válidos (de {len(falta_dia)})", len(validos), border=True,
                help="Dias com pelo menos 80 % dos minutos lidos")

    st.subheader("Calendário do consumo")
    cal = kwh.to_frame("kWh")
    cal["semana"] = cal.index - pd.to_timedelta(cal.index.dayofweek, unit="D")
    cal["dia_sem"] = cal.index.dayofweek
    cal["txt"] = cal.index.strftime("%d/%m/%Y")
    grid = cal.pivot(index="dia_sem", columns="semana", values="kWh")
    txt = cal.pivot(index="dia_sem", columns="semana", values="txt")
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=["seg", "ter", "qua", "qui", "sex", "sáb", "dom"],
        customdata=txt.values, colorscale=[[i / 6, c_] for i, c_ in enumerate(AZUIS)],
        xgap=2, ygap=2, hoverongaps=False,
        colorbar=dict(title="kWh/dia", thickness=10, len=0.9),
        hovertemplate="%{customdata}<br><b>%{z:.1f} kWh</b><extra></extra>"))
    meses = pd.date_range(cal.index.min(), cal.index.max(), freq="MS")
    fig.update_layout(hovermode="closest", yaxis=dict(autorange="reversed", showgrid=False),
                      xaxis=dict(tickvals=meses, showline=False, ticks="",
                                 ticktext=[f"{MESES[m.month - 1]}<br>{m.year}" if m.month in (1, 5) or m == meses[0]
                                           else MESES[m.month - 1] for m in meses]))
    mostrar(fig, 260)
    st.caption("Cada quadrado é um dia. Quanto mais escuro, mais se consumiu. Os buracos são os dias excluídos; "
               "os quadrados muito claros em agosto são as férias (casa vazia).")

    st.subheader("Dias com minutos em falta")
    f = falta_dia[falta_dia > 0]
    faltas = pd.DataFrame({"dia": f.index.strftime("%d/%m/%Y"), "min": (f.values * 1440).round().astype(int),
                           "tratamento": np.where(f.index.isin(validos), "interpolado (dia mantido)", "dia excluído")})
    faltas = faltas.sort_values("min")
    fig = px.bar(faltas, x="min", y="dia", orientation="h", color="tratamento", text="min", log_x=True,
                 color_discrete_map={"interpolado (dia mantido)": CINZA, "dia excluído": VERMELHO},
                 labels={"min": "minutos em falta (escala log)", "dia": ""},
                 hover_data={"min": True, "tratamento": True, "dia": True})
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(hovermode="closest", bargap=0.35, legend_title_text="", yaxis=dict(type="category", gridcolor="rgba(0,0,0,0)"),
                      xaxis=dict(gridcolor="#f0ebfa", showgrid=True, dtick=1))
    mostrar(fig, 560)
    st.caption(f"Só {len(f)} dos {len(falta_dia)} dias têm alguma falta, e quase sempre de 1 ou 2 minutos. "
               "Lacunas até 3 h foram interpoladas; os 4 dias a vermelho tinham lacunas longas e foram excluídos.")

    with st.expander("Ver as 10 maiores lacunas"):
        st.dataframe(lacunas.sort_values("minutos", ascending=False).head(10), hide_index=True,
                     column_config={"inicio": st.column_config.DatetimeColumn("início", format="DD/MM/YYYY HH:mm"),
                                    "fim": st.column_config.DatetimeColumn("fim", format="DD/MM/YYYY HH:mm"),
                                    "minutos": st.column_config.ProgressColumn("minutos", format="%d",
                                                                               min_value=0, max_value=1440),
                                    "duracao_horas": st.column_config.NumberColumn("horas", format="%.1f")})


# ----------------------------------------------------------------------------------------------
# 2. Padrões de consumo
# ----------------------------------------------------------------------------------------------
elif secao.startswith("2"):
    cabecalho("Padrões de consumo", "Como o consumo muda ao longo do dia, da semana e do ano.")
    tratado = ler_tratado()

    c = st.columns(3)
    variavel = c[0].selectbox("Variável", list(NOMES), format_func=NOMES.get)
    gran = c[1].radio("Granularidade", ["Hora", "Dia", "Mês"], index=1, horizontal=True)
    ini, fim = c[2].date_input("Intervalo de datas", (tratado.index.min().date(), tratado.index.max().date()),
                               min_value=tratado.index.min().date(), max_value=tratado.index.max().date())
    serie = tratado.loc[str(ini):str(fim), variavel].resample({"Hora": "h", "Dia": "D", "Mês": "MS"}[gran]).mean()
    fig = px.line(x=serie.index, y=serie.values, labels={"x": "", "y": f"{NOMES[variavel]}, média por {gran.lower()}"},
                  color_discrete_sequence=[AZUL])
    mostrar(fig)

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
        fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=1, color="white")))
        fig.update_layout(hovermode="closest", legend=dict(orientation="v", x=1.01, y=1, yanchor="top"))
        mostrar(fig, 520)
        st.caption("Cada ponto é um dia. PC1 = quanto se consome no dia; PC2 = consumo de madrugada; "
                   "PC3 = padrão de dia útil (pico às 7h) contra fim de semana (consumo à tarde).")


# ----------------------------------------------------------------------------------------------
# 3. Previsão do dia seguinte
# ----------------------------------------------------------------------------------------------
elif secao.startswith("3"):
    cabecalho("Previsão do consumo do dia seguinte", "Modelo da Parte III contra o baseline do mesmo dia da semana anterior.")
    prev = ler_output("3_previsoes.csv", parse_dates=["dia"])
    variaveis = ler_output("3_variaveis_selecionadas.csv")
    if prev is None:
        st.warning("Previsões ainda não disponíveis: corra primeiro o notebook da Parte III.")
    else:
        mae = lambda col: (prev[col] - prev["real"]).abs().mean()
        c = st.columns(3)
        c[0].metric("Erro médio do modelo", f"{mae('previsto'):.1f} kWh/dia".replace(".", ","), border=True)
        c[1].metric("Erro médio do baseline", f"{mae('baseline'):.1f} kWh/dia".replace(".", ","), border=True)
        c[2].metric("Melhoria face ao baseline", f"{100 * (1 - mae('previsto') / mae('baseline')):.0f} %", border=True)

        fig = go.Figure()
        fig.add_scatter(x=prev["dia"], y=prev["real"], name="real", line=dict(color="#4b4060", width=1.5))
        fig.add_scatter(x=prev["dia"], y=prev["previsto"], name="previsto (variáveis selecionadas)",
                        line=dict(color=AZUL, width=2))
        fig.add_scatter(x=prev["dia"], y=prev["baseline"], name="baseline (mesmo dia da semana anterior)",
                        line=dict(color=LARANJA, width=1, dash="dot"))
        fig.update_layout(yaxis_title="Energia por dia (kWh)", legend=dict(orientation="h", y=1.1))
        mostrar(fig)
        st.caption("Cada dia foi previsto por um modelo treinado só com dias anteriores (validação temporal).")

        st.subheader("Erro por período")
        periodo = st.radio("Agrupar por", ["mês", "fold da validação"], horizontal=True)
        grupo = prev["dia"].dt.to_period("M").astype(str) if periodo == "mês" else prev["fold"].astype(str)
        erro = pd.DataFrame({"modelo": (prev["previsto"] - prev["real"]).abs(),
                             "baseline": (prev["baseline"] - prev["real"]).abs()}).groupby(grupo.values).mean()
        fig = px.bar(erro, barmode="group", labels={"index": periodo, "value": "erro médio (kWh/dia)", "variable": ""},
                     color_discrete_map={"modelo": AZUL, "baseline": LARANJA})
        fig.update_layout(hovermode="closest", bargap=0.3, bargroupgap=0.08)
        mostrar(fig, 360)

        if variaveis is not None:
            st.subheader("Variáveis selecionadas na Parte III")
            st.dataframe(variaveis, hide_index=True)


# ----------------------------------------------------------------------------------------------
# 4. Monitorização
# ----------------------------------------------------------------------------------------------
else:
    cabecalho("Monitorização do fluxo", "Replay leitura a leitura e alarmes de consumo anormal.")

    st.subheader("Alarmes de anomalia (z-score em médias de 15 min)")
    c = st.columns(2)
    horas = c[0].select_slider("Janela de comparação (horas)", [1, 3, 6, 12, 24, 48, 168], value=24)
    limiar = c[1].slider("Limiar do |z|", 2.0, 8.0, 5.0, 0.5)
    with st.spinner("A calcular os z-scores do fluxo..."):
        z = zscores(horas)
    alarmes = z[z.abs() > limiar]
    n_dias = media_15min().index.normalize().nunique()

    c = st.columns(3)
    c[0].metric("Alarmes no período todo", len(alarmes), border=True)
    c[1].metric("Alarmes por dia", f"{len(alarmes) / n_dias:.2f}".replace(".", ","), border=True)
    c[2].metric("Alarmes por mês", f"{30.4 * len(alarmes) / n_dias:.0f}", border=True)

    # Efeito do limiar na quantidade de alarmes, para a janela escolhida
    limiares = np.arange(2.0, 8.01, 0.5)
    efeito = pd.DataFrame({"limiar": limiares, "alarmes por mês": [30.4 * (z.abs() > l).sum() / n_dias for l in limiares]})
    fig = px.line(efeito, x="limiar", y="alarmes por mês", markers=True, color_discrete_sequence=[AZUL])
    fig.add_vline(x=limiar, line_dash="dot", line_color=BORDO)
    fig.update_layout(height=280, title=f"Alarmes por mês conforme o limiar (janela de {horas} h)")
    mostrar(fig)

    q15 = media_15min()
    ini, fim = st.date_input("Período a mostrar", (pd.Timestamp("2008-08-01").date(), pd.Timestamp("2008-09-07").date()),
                             min_value=q15.index.min().date(), max_value=q15.index.max().date())
    q = q15.loc[str(ini):str(fim)]
    a = alarmes.loc[str(ini):str(fim)]
    fig = go.Figure()
    fig.add_scatter(x=q.index, y=q.values, name="média de 15 min", line=dict(color=CINZA, width=1))
    fig.add_scatter(x=a.index, y=q15.reindex(a.index), mode="markers", name="alarme",
                    marker=dict(color=BORDO, size=9), customdata=a.values,
                    hovertemplate="%{x}<br>%{y:.2f} kW<br>z = %{customdata:.1f}<extra></extra>")
    fig.update_layout(yaxis_title="Potência ativa (kW)", legend=dict(orientation="h", y=1.1))
    mostrar(fig)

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
        mostrar(fig)