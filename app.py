"""
app.py - Dashboard LusoEnergia (Streamlit + Plotly).

Correr a partir da raiz do projeto, DEPOIS dos três notebooks (01 -> 02 -> 03):
    streamlit run app.py          (no Windows, se não funcionar: python -m streamlit run app.py)

Páginas (menu no topo):
    Início             resumo do projeto e principais descobertas
    1. Visão geral     qualidade dos dados (enunciado 9.1)
    2. Padrões         sazonalidade com filtros + mapa dos dias (PCA) (9.2)
    3. Previsão        consumo do dia seguinte, Parte III (9.3)
    4. Monitorização   replay do fluxo + alarmes z-score com controlos (9.4)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.utils import carregar_dados, reindexar_minuto, missing_por_dia
from src.utils import energia_diaria as agregar_por_dia
from src.fluxo import Welford, JanelaDeslizante, EWMA, AlarmeZ

RAIZ = Path(__file__).resolve().parent
TRATADO = RAIZ / "data" / "processed" / "consumo_tratado.csv"
OUT = RAIZ / "outputs"

AZUL, VERMELHO, CINZA, LARANJA, TINTA = "#2f6b4f", "#b5523b", "#cfc6b2", "#c8902e", "#2b2a22"   # AZUL = verde principal
BORDO = VERMELHO                                    # alarmes e EWMA
COR_EST = {"Inverno": "#4a6fa5", "Primavera": "#6aa84f", "Verão": "#e0b03a", "Outono": "#b5523b"}
AZUIS = ["#f4efe2", "#dfe6cf", "#bcd3a8", "#8fb87f", "#5f9a5c", "#3a7a45", "#1f5130"]   # escala de verdes
NOMES = {"Global_active_power": "Potência ativa (kW)", "Global_reactive_power": "Potência reativa (kVAr)",
         "Global_intensity": "Intensidade (A)",
         "Sub_metering_1": "Cozinha (Wh por minuto)", "Sub_metering_2": "Lavandaria + frigorífico (Wh por minuto)",
         "Sub_metering_3": "Aquecedor de água + AC (Wh por minuto)"}
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
DESVIO_MIN = 0.1                                    # kW, o mesmo do notebook da Parte IV

# Tema verde e bege: o Streamlit lê-o de .streamlit/config.toml. Se não existir, é criado aqui
# (fica ativo a partir da próxima vez que o dashboard for aberto). Se o tema mudar, o ficheiro é reescrito.
TEMA = """[theme]
base = "light"
primaryColor = "#2f6b4f"
backgroundColor = "#fbf8f1"
secondaryBackgroundColor = "#f1ead9"
textColor = "#2b2a22"
font = "sans serif"
"""
_cfg = Path.cwd() / ".streamlit" / "config.toml"
if not _cfg.exists() or _cfg.read_text(encoding="utf-8") != TEMA:
    try:
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(TEMA, encoding="utf-8")
    except OSError:
        pass

st.set_page_config(page_title="LusoEnergia — Consumo da habitação", page_icon="ϟ", layout="wide",
                   initial_sidebar_state="collapsed")

# Aspeto comum a todos os gráficos (fundo limpo, grelha discreta, tooltip branco)
pio.templates["luso"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=TINTA),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[AZUL, LARANJA, "#4a6fa5", VERMELHO, "#8fb87f", "#7a6f5c", "#1f5130", "#e0b03a"],
    xaxis=dict(showgrid=False, linecolor="#e0d8c5", ticks="outside", tickcolor="#e0d8c5", zeroline=False,
               tickformatstops=[dict(dtickrange=[None, 86400000], value="%Hh%M"),        # datas em formato PT
                                dict(dtickrange=[86400000, "M1"], value="%d/%m"),
                                dict(dtickrange=["M1", None], value="%m/%Y")]),
    yaxis=dict(gridcolor="#ece5d4", zeroline=False, linecolor="rgba(0,0,0,0)"),
    margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
    hoverlabel=dict(bgcolor="white", bordercolor="#e0d8c5", font=dict(color=TINTA)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    title=dict(font=dict(size=15), x=0, xanchor="left")))
pio.templates.default = "plotly_white+luso"
px.defaults.template = "plotly_white+luso"

st.markdown("""
<style>
/* Fundo claro sempre, mesmo que o browser/Streamlit esteja em modo escuro */
.stApp, [data-testid="stHeader"] {background: #fbf8f1 !important; color: #2b2a22 !important;}
.stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] * {color: #2b2a22;}
[data-testid="stCaptionContainer"] p, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: #7a6f5c !important;}
[data-testid="stSidebar"] * {color: #2b2a22;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] > div, .stDateInput input, .stSelectbox div[role="combobox"] {
    background: #f5efe2 !important; color: #2b2a22 !important; border-color: #e3dccb !important;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="calendar"] {background: #fbf8f1 !important; color: #2b2a22 !important;}
[data-testid="stExpander"] details {background: #fbf8f1; border-color: #e6dfcc;}
[data-testid="stExpander"] summary {color: #2b2a22;}
[data-testid="stDataFrame"] {background: #fbf8f1;}
/* radio e slider em verde */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {background: #fbf8f1 !important; border: 2px solid #a9c4a0 !important;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div:first-child {background: #2f6b4f !important; border-color: #2f6b4f !important;}
[data-testid="stSlider"] [role="slider"] {background: #2f6b4f !important; box-shadow: none !important;}
[data-testid="stSliderThumbValue"] {color: #2f6b4f !important;}
hr {border-color: #e3dccb !important;}
.block-container {padding-top: 3.5rem; max-width: 1300px;}
h2, h3 {font-weight: 650; letter-spacing: -0.01em;}
[data-testid="stMetric"] {background: #f5efe2; border: 1px solid #e6dfcc; border-left: 4px solid #2f6b4f; border-radius: 12px; padding: 14px 18px;}
[data-testid="stMetricLabel"] p {color: #7a6f5c; font-size: 0.85rem;}
[data-testid="stMetricValue"] {font-weight: 650; color: #1f4d36;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #f1ead9 0%, #f8f4ea 100%);}
h2, h3 {color: #1f4d36;}
.hero {border-bottom: 2px solid #e3dccb; padding: 0 0 12px 0; margin-bottom: 1.2rem;}
.hero h1, .hero h1 span {color: #1f4d36 !important; font-size: 1.9rem; margin: 0; padding: 0;}
.hero p {color: #7a6f5c; margin: 4px 0 0 0; font-size: 1.02rem;}
.hero.grande h1 {font-size: 2.4rem;}
.hero.grande p {font-size: 1.1rem; max-width: 820px;}
.ideia {background: #f8f4ea; border: 1px solid #e6dfcc; border-radius: 12px; padding: 14px 18px; margin: 0.4rem 0 1rem 0;}
.ideia b {color: #1f4d36;}
.num {font-size: 2rem; font-weight: 700; color: #2f6b4f; line-height: 1.1;}
.rodape {color: #8f846d; font-size: 0.8rem; text-align: center; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #e6dfcc;}
</style>""", unsafe_allow_html=True)


def cabecalho(titulo, texto):
    st.markdown(f'<div class="hero"><h1>{titulo}</h1><p>{texto}</p></div>', unsafe_allow_html=True)


def mostrar(fig, altura=None, clicavel=False, key=None):
    """Mostra um gráfico Plotly. Com clicavel=True devolve o ponto em que o utilizador clicou."""
    if altura:
        fig.update_layout(height=altura)
    fig.update_xaxes(tickformatstops=[dict(dtickrange=[None, 86400000], value="%Hh%M"),   # datas à portuguesa
                                      dict(dtickrange=[86400000, "M1"], value="%d/%m"),
                                      dict(dtickrange=["M1", None], value="%m/%Y")])
    if clicavel:
        return st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False},
                               on_select="rerun", selection_mode="points", key=key)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def ideia(texto):
    """Caixa curta com a mensagem principal de um gráfico (em linguagem simples)."""
    st.markdown(f'<div class="ideia">{texto}</div>', unsafe_allow_html=True)


def rodape():
    st.markdown('<div class="rodape">LusoEnergia · Projeto de Análise de Dados · Dados: UCI «Individual household '
                'electric power consumption» (Sceaux, França), janela de maio de 2008 a outubro de 2009 · '
                'Temperatura: Open-Meteo · Reprodutível: janela de dados escolhida com a seed 107335, '
                't-SNE com seed 42</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------
# Dados (lidos uma vez e guardados em cache: mudar um controlo não volta a ler os ficheiros)
# ----------------------------------------------------------------------------------------------
@st.cache_data
def qualidade():
    """% de minutos em falta e nº de dias sem nenhuma leitura, nos dados brutos (antes do tratamento)."""
    bruto = carregar_dados()
    falta_dia = missing_por_dia(bruto)
    return 100 * reindexar_minuto(bruto)["Global_active_power"].isna().mean(), int((falta_dia == 1).sum())


@st.cache_data
def ler_tratado():
    return pd.read_csv(TRATADO, index_col=0, parse_dates=True)


@st.cache_data
def energia_diaria():
    """kWh de cada dia; dias com menos de 80 % dos minutos ficam NaN (src/utils.py, a mesma conta da Parte III)."""
    return agregar_por_dia(ler_tratado())["Global_active_power"]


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


@st.cache_data
def perfis_diarios():
    """Consumo médio de cada hora (kW), uma linha por dia: a mesma matriz da PCA da Parte II."""
    p = ler_tratado()["Global_active_power"]
    return p.groupby([p.index.normalize(), p.index.hour]).mean().unstack()


def ler_output(nome, **kw):
    caminho = OUT / nome
    return pd.read_csv(caminho, **kw) if caminho.exists() else None


# ----------------------------------------------------------------------------------------------
# Números-chave reutilizados na página inicial
# ----------------------------------------------------------------------------------------------
AUS_INI, AUS_FIM = pd.Timestamp("2008-08-06"), pd.Timestamp("2008-08-30")      # casa vazia (Parte II, 2.1)
num = lambda v, casas=1: f"{v:.{casas}f}".replace(".", ",")


@st.cache_data
def numeros_chave():
    kwh = energia_diaria().dropna()
    sem_aus = kwh[(kwh.index < AUS_INI) | (kwh.index > AUS_FIM)]
    inv = sem_aus[sem_aus.index.month.isin([12, 1, 2])].mean()
    ver = sem_aus[sem_aus.index.month.isin([6, 7, 8])].mean()
    fds = sem_aus[sem_aus.index.dayofweek >= 5].mean()
    util = sem_aus[sem_aus.index.dayofweek < 5].mean()
    aus = kwh.loc[AUS_INI:AUS_FIM].mean()
    return dict(media=kwh.mean(), inv=inv, ver=ver, fds=fds, util=util, aus=aus)


# ----------------------------------------------------------------------------------------------
# Início
# ----------------------------------------------------------------------------------------------
def pagina_inicio():
    st.markdown('<div class="hero grande"><h1> Como consome esta casa?</h1>'
                '<p>Análise de dezoito meses (2008-08-06 a 2010-01-31) de leituras ao minuto de uma habitação em Sceaux (França), transformados em '
                'respostas para a LusoEnergia: quanto se consome, quando, quanto se vai consumir amanhã e '
                'quando é que alguma coisa está fora do normal.</p></div>', unsafe_allow_html=True)
    k = numeros_chave()

    st.subheader("O que descobrimos")
    c = st.columns(4)
    with c[0].container(border=True):
        st.markdown(f'<div class="num">−{100 * (1 - k["ver"] / k["inv"]):.0f} %</div>', unsafe_allow_html=True)
        st.markdown(f"**O verão consome muito menos.** {num(k['ver'])} kWh/dia no verão contra {num(k['inv'])} kWh/dia "
                    "no inverno. A maior parte da diferença está no consumo não submedido.")
    with c[1].container(border=True):
        st.markdown('<div class="num">25 dias</div>', unsafe_allow_html=True)
        st.markdown(f"**Casa vazia em agosto de 2008.** O consumo entre 6 e 30 de agosto cai para {num(k['aus'])} kWh/dia, a cozinha "
                    "fica a zero e a rotina desaparece: muito provavelmente, férias.")
    with c[2].container(border=True):
        st.markdown(f'<div class="num">+{100 * (k["fds"] / k["util"] - 1):.0f} %</div>', unsafe_allow_html=True)
        st.markdown(f"**Ao fim de semana consome-se mais.** {num(k['fds'])} kWh/dia ao sábado e domingo contra "
                    f"{num(k['util'])} nos dias úteis: a família passa mais tempo em casa.")
    with c[3].container(border=True):
        z = zscores(24)
        n_dias = media_15min().index.normalize().nunique()
        st.markdown(f'<div class="num">≈{30.4 * (z.abs() > 5).sum() / n_dias:.0f} / mês</div>', unsafe_allow_html=True)
        st.markdown("**Alarmes de consumo anormal.** Avisam quando, num quarto de hora, a casa tem gastos anormais, baixos ou elevados"
                    " relativamente às 24 horas anteriores (ex.: um aparelho esquecido ligado ou um corte).")

    st.subheader("Explorar")
    c = st.columns(4)
    descricoes = [
        ("visao", "Quanto se consome, dia a dia, ao longo dos 18 meses."),
        ("padroes", "Dia, semana e ano: quando se consome mais, e o mapa dos dias."),
        ("previsao", "O consumo previsto para o dia seguinte contra o real."),
        ("monitor", "O fluxo minuto a minuto e os alarmes, com controlos para o operador."),
    ]
    for col, (chave, texto) in zip(c, descricoes):
        with col.container(border=True):
            st.page_link(PAGINAS[chave], label=f"**{PAGINAS[chave].title}**", icon=PAGINAS[chave].icon)
            st.caption(texto)
    rodape()


# ----------------------------------------------------------------------------------------------
# 1. Visão geral e qualidade dos dados
# ----------------------------------------------------------------------------------------------
def pagina_visao():
    cabecalho("Visão geral", "Quanto se consome, dia a dia, ao longo dos 18 meses.")
    kwh = energia_diaria()
    k = numeros_chave()
    ideia(f"<b>Em resumo:</b> a casa gasta em média {num(k['media'])} kWh por dia. Consome-se bastante mais no "
          "inverno do que no verão, e em agosto de 2008 a casa esteve vazia durante quase um mês.")

    pct_falta, dias_sem = qualidade()
    c = st.columns(4)
    c[0].metric("Consumo médio diário", f"{num(kwh.mean())} kWh", border=True)
    c[1].metric("Minutos em falta", f"{num(pct_falta, 2)} %", border=True,
                help="Nos dados brutos. As lacunas até 3 horas foram preenchidas.")
    c[2].metric("Dias sem nenhuma leitura", dias_sem, border=True)
    c[3].metric("Dias com dados completos", f"{kwh.notna().sum()} de {len(kwh)}", border=True,
                help="Dias com pelo menos 80 % dos minutos lidos. Os outros ficam de fora das análises por dia.")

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
    st.caption("Cada quadrado é um dia. Quanto mais escuro, mais se consumiu. Os quadrados muito claros em agosto "
               "de 2008 são as férias (casa vazia); os poucos buracos são dias sem dados suficientes.")

    rodape()


# ----------------------------------------------------------------------------------------------
# 2. Padrões de consumo
# ----------------------------------------------------------------------------------------------
def pagina_padroes():
    cabecalho("Padrões de consumo", "Como o consumo muda ao longo do dia, da semana e do ano.")
    k = numeros_chave()
    ideia(f"<b>Em resumo:</b> consome-se mais no inverno ({num(k['inv'])} kWh/dia) do que no verão "
          f"({num(k['ver'])}), e mais ao fim de semana ({num(k['fds'])}) do que nos dias úteis ({num(k['util'])}). "
          "Os picos do dia são de manhã cedo e ao fim da tarde.")

    st.subheader("Evolução ao longo do tempo")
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
    st.subheader("A semana típica, hora a hora")
    p = tratado.loc[str(ini):str(fim), "Global_active_power"].dropna()
    semana = p.groupby([p.index.dayofweek, p.index.hour]).mean().unstack()
    fig = go.Figure(go.Heatmap(z=semana.values, x=[f"{h}h" for h in semana.columns],
                               y=["seg", "ter", "qua", "qui", "sex", "sáb", "dom"], xgap=1, ygap=1,
                               colorscale=[[i / 6, c_] for i, c_ in enumerate(AZUIS)],
                               colorbar=dict(title="kW", thickness=10),
                               hovertemplate="%{y}, %{x}<br><b>%{z:.2f} kW</b><extra></extra>"))
    fig.update_layout(hovermode="closest", yaxis=dict(autorange="reversed", showgrid=False),
                      xaxis=dict(showgrid=False, dtick=2))
    mostrar(fig, 300)
    st.caption("Potência média de cada hora de cada dia da semana, no intervalo de datas escolhido acima. "
               "Quanto mais escuro, mais consumo.")

    st.subheader("Mapa dos dias")
    scores = ler_output("2_2_scores_projecoes.csv", parse_dates=["dia"])
    if scores is None:
        st.warning("Falta outputs/2_2_scores_projecoes.csv: corra primeiro o notebook das Partes I e II.")
        rodape()
        return
    vista = st.radio("O que comparar", ["Estações do ano", "Dias úteis e fins de semana"], horizontal=True)
    eixo_y, grupo = ("PC2", "estacao") if vista == "Estações do ano" else ("PC3", "tipo_dia")
    ideia("<b>Como ler:</b> cada ponto é um dia; dias com um consumo parecido ao longo das 24 horas ficam perto "
          "uns dos outros. <b>Mais à direita</b> = dias em que se gastou mais. "
          + ("<b>Mais acima</b> = dias com mais consumo de madrugada." if eixo_y == "PC2"
             else "<b>Mais acima</b> = dias com rotina de dia útil; mais abaixo, rotina de fim de semana.")
          + " <b>Clica num ponto</b> para ver como foi esse dia.")

    scores["dia_txt"] = scores["dia"].dt.strftime("%d/%m/%Y")
    scores["kWh"] = energia_diaria().reindex(scores["dia"]).to_numpy()
    scores["grupo"] = np.where(scores["ausencia"], "Casa vazia (férias)", scores[grupo])
    ordem = (list(COR_EST) if grupo == "estacao" else ["Dia útil", "Fim de semana"]) + ["Casa vazia (férias)"]
    fig = px.scatter(scores, x="PC1", y=eixo_y, color="grupo", category_orders={"grupo": ordem},
                     color_discrete_map={**COR_EST, "Dia útil": AZUL, "Fim de semana": LARANJA,
                                         "Casa vazia (férias)": "#a89f8c"},
                     custom_data=["dia_txt"],
                     hover_data={"dia_txt": True, "kWh": ":.1f", "PC1": False, eixo_y: False, "grupo": False},
                     labels={"dia_txt": "dia", "kWh": "consumo do dia (kWh)"})
    fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(width=0.5, color="white")))
    fig.update_layout(hovermode="closest", legend=dict(orientation="h", y=1.02, x=0, title=None),
                      xaxis=dict(title="dias de pouco consumo  ←  ·  →  dias de muito consumo", showticklabels=False,
                                 showgrid=False, zeroline=False),
                      yaxis=dict(title=("madrugada calma  ←  ·  →  madrugada com consumo" if eixo_y == "PC2"
                                        else "fim de semana  ←  ·  →  dia útil"),
                                 showticklabels=False, showgrid=False, zeroline=False))
    evento = mostrar(fig, 520, clicavel=True, key="mapa_dias")
    perfis = perfis_diarios().reindex(scores["dia"])
    st.caption("Os eixos resumem as 24 horas de cada dia em dois números, calculados com uma PCA na Parte II.")

    # O dia em que se clicou
    pontos = evento.selection.points if evento and evento.selection else []
    if pontos:
        dia = pd.Timestamp(pd.to_datetime(pontos[0]["customdata"][0], dayfirst=True))
        linha = scores.set_index("dia").loc[dia]
        st.markdown(f"**{dia:%d/%m/%Y} · {linha['tipo_dia']} · {linha['estacao']} · "
                    f"{num(linha['kWh'])} kWh no dia**")
        fig = go.Figure()
        fig.add_scatter(x=list(range(24)), y=perfis.mean().values, name="média de todos os dias",
                        line=dict(color="#a89f8c", width=1.5, dash="dot"))
        fig.add_scatter(x=list(range(24)), y=perfis.loc[dia].values, name=f"{dia:%d/%m/%Y}",
                        line=dict(color=AZUL, width=3), fill="tozeroy", fillcolor="rgba(47,107,79,0.10)")
        fig.update_layout(yaxis_title="kW", xaxis_title="hora do dia", xaxis=dict(dtick=3, tickformatstops=[]))
        mostrar(fig, 300)
    else:
        st.info("Clica num ponto do mapa para ver as 24 horas desse dia.", icon=":material/touch_app:")
    rodape()


# ----------------------------------------------------------------------------------------------
# 3. Previsão do dia seguinte
# ----------------------------------------------------------------------------------------------
def pagina_previsao():
    cabecalho("Previsão do consumo do dia seguinte", "Modelo da Parte III contra o baseline do mesmo dia da semana anterior.")
    ideia("<b>Como funciona:</b> cada dia é previsto só com o que se sabia na véspera (consumo dos dias anteriores, "
          "temperatura e calendário). Compara-se com uma previsão ingénua: repetir o consumo do mesmo dia da semana "
          "anterior. O modelo segue melhor o consumo real; os maiores erros são nas férias e no inverno.")
    prev = ler_output("3_previsoes.csv", parse_dates=["dia"])
    variaveis = ler_output("3_variaveis_selecionadas.csv")
    if prev is None:
        st.warning("Previsões ainda não disponíveis: corra primeiro o notebook da Parte III.")
    else:
        ver = st.radio("Ver", ["média por semana", "dia a dia"], horizontal=True)
        serie = prev.set_index("dia")[["real", "previsto", "baseline"]]
        if ver == "média por semana":
            serie = serie.resample("W-MON", label="left", closed="left").mean().dropna(how="all")
        fig = go.Figure()
        fig.add_vrect(x0=AUS_INI, x1=AUS_FIM, fillcolor="#a89f8c", opacity=0.15, line_width=0,
                      annotation_text="casa vazia", annotation_position="top left",
                      annotation_font=dict(color="#7a6f5c", size=12))
        fig.add_scatter(x=serie.index, y=serie["real"], name="consumo real", mode="lines",
                        line=dict(color="rgba(0,0,0,0)"), fill="tozeroy", fillcolor="rgba(207,198,178,0.55)",
                        hovertemplate="%{y:.1f} kWh")
        fig.add_scatter(x=serie.index, y=serie["baseline"], name="previsão simples (mesmo dia da semana anterior)",
                        line=dict(color=LARANJA, width=1.5, dash="dot"), hovertemplate="%{y:.1f} kWh")
        fig.add_scatter(x=serie.index, y=serie["previsto"], name="previsão do modelo",
                        line=dict(color=AZUL, width=2.5), hovertemplate="%{y:.1f} kWh")
        fig.update_layout(yaxis_title="Consumo por dia (kWh)", legend=dict(orientation="h", y=1.08),
                          xaxis=dict(rangeslider=dict(visible=True, thickness=0.06)))
        mostrar(fig, 440)
        st.caption("Bege = o que a casa consumiu. Verde = o que o modelo previu na véspera. Pontilhado = repetir o "
                   "consumo do mesmo dia da semana anterior. Arrasta a barra de baixo para fazer zoom. "
                   "Cada dia foi previsto por um modelo treinado só com dias anteriores.")

        st.subheader("Erro por período")
        periodo = st.radio("Agrupar por", ["mês", "fold da validação"], horizontal=True)
        grupo = prev["dia"].dt.to_period("M").astype(str) if periodo == "mês" else prev["fold"].astype(str)
        erro = pd.DataFrame({"modelo": (prev["previsto"] - prev["real"]).abs(),
                             "previsão simples": (prev["baseline"] - prev["real"]).abs()}).groupby(grupo.values).mean()
        fig = px.bar(erro, barmode="group", labels={"index": periodo, "value": "erro médio (kWh/dia)", "variable": ""},
                     color_discrete_map={"modelo": AZUL, "previsão simples": LARANJA})
        fig.update_layout(hovermode="closest", bargap=0.3, bargroupgap=0.08)
        mostrar(fig, 360)

        if variaveis is not None:
            st.subheader("Variáveis que explicam o consumo")
            st.caption("As 10 variáveis que o modelo usa, escolhidas na Parte III. Votos = quantas vezes cada uma foi "
                       "escolhida pelos 3 métodos de seleção nos 5 períodos de teste (máximo 15).")
            st.dataframe(variaveis[["variavel", "descricao", "total_15"]], hide_index=True,
                         column_config={"variavel": "variável", "descricao": "o que é",
                                        "total_15": st.column_config.ProgressColumn("votos (de 15)", format="%d",
                                                                                    min_value=0, max_value=15)})
    rodape()


# ----------------------------------------------------------------------------------------------
# 4. Monitorização
# ----------------------------------------------------------------------------------------------
def pagina_monitorizacao():
    cabecalho("Monitorização", "O consumo em tempo real e os alarmes de consumo fora do normal.")
    ideia("<b>Como funciona:</b> a cada 15 minutos, o consumo da casa é comparado com o das horas anteriores. "
          "Se for muito diferente do habitual, há um alarme. Muda as regras abaixo e vê quantos alarmes o "
          "operador receberia.")

    # ---------------- 1. Quantos alarmes vou receber? ----------------
    st.subheader("Quantos alarmes vou receber?")
    JANELAS = {6: "as 6 horas anteriores", 24: "as 24 horas anteriores", 48: "as 48 horas anteriores", 168: "os 7 dias anteriores"}
    NAS = {6: "nas 6 horas anteriores", 24: "nas 24 horas anteriores", 48: "nas 48 horas anteriores", 168: "nos 7 dias anteriores"}
    SENSIB = {3.0: "muito sensível", 4.0: "sensível", 5.0: "normal (recomendado)", 6.0: "pouco sensível",
              8.0: "só casos extremos"}
    c = st.columns(2, gap="large")
    horas = c[0].select_slider("Comparar cada quarto de hora com", list(JANELAS), value=24, format_func=JANELAS.get,
                               help="Janela do z-score: o período com que cada quarto de hora é comparado.")
    limiar = c[1].select_slider("Sensibilidade do alarme", list(SENSIB), value=5.0, format_func=SENSIB.get,
                                help="Limiar do z-score (3, 4, 5, 6 ou 8). Menos sensível = menos alarmes.")
    st.caption("**Regra recomendada:** comparar com as 24 horas anteriores, com sensibilidade normal (limiar 5). "
               "A janela anda com o tempo: um alarme às 14h15 de domingo compara com o consumo desde as 14h15 de sábado.")
    with st.spinner("A calcular os alarmes..."):
        z = zscores(horas)
    alarmes = z[z.abs() > limiar]
    q15 = media_15min()
    n_dias = q15.index.normalize().nunique()
    por_mes = 30.4 * len(alarmes) / n_dias
    st.markdown(f'<div class="ideia" style="font-size:1.15rem">Com estas regras, o operador receberia '
                f'<span class="num" style="font-size:1.6rem">≈ {por_mes:.0f}</span> alarmes por mês '
                f'<span style="color:#7a6f5c">({len(alarmes)} nos 18 meses)</span>.</div>', unsafe_allow_html=True)

    # Calendário: cada quadrado é um dia, a cor diz quantos alarmes houve nesse dia
    st.markdown("**Em que dias houve alarmes**")
    por_dia = alarmes.groupby(alarmes.index.normalize()).size()
    dias = pd.date_range(q15.index.min().normalize(), q15.index.max().normalize(), freq="D")
    cal = pd.DataFrame({"n": por_dia.reindex(dias, fill_value=0)}, index=dias)
    cal.loc[~cal.index.isin(q15.index.normalize()), "n"] = np.nan          # dias sem leituras ficam em branco
    cal["semana"] = cal.index - pd.to_timedelta(cal.index.day_of_week, unit="D")
    cal["dia_sem"] = cal.index.day_of_week
    cal["txt"] = cal.index.strftime("%d/%m/%Y")
    grid = cal.pivot(index="dia_sem", columns="semana", values="n")
    txt = cal.pivot(index="dia_sem", columns="semana", values="txt")
    topo = max(3, int(np.nanmax(grid.values)) if np.isfinite(np.nanmax(grid.values)) else 3)
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=["seg", "ter", "qua", "qui", "sex", "sáb", "dom"],
        customdata=txt.values, zmin=0, zmax=topo, xgap=2, ygap=2,
        colorscale=[[0, "#efe9dc"], [0.001, "#f3d2c4"], [0.35, "#d98a6c"], [1, "#8c3523"]],
        colorbar=dict(title="alarmes", thickness=10, len=0.9),
        hovertemplate="%{customdata}<br>%{z:.0f} alarme(s)<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    meses = pd.date_range(dias.min().to_period("M").to_timestamp(), dias.max(), freq="MS")
    fig.update_xaxes(showgrid=False, tickvals=meses,
                     ticktext=[MESES[m.month - 1] + (f"<br>{m.year}" if m.month in (1, 5) and (m.month == 1 or m == meses[0]) else "")
                               for m in meses])
    fig.update_layout(hovermode="closest")
    mostrar(fig, 260)
    st.caption("Cada quadrado é um dia. Bege = sem alarmes; quanto mais vermelho, mais alarmes nesse dia.")

    # ---------------- 2. O que aconteceu nesse dia ----------------
    st.subheader("O que aconteceu nesse dia")
    dia_default = por_dia.idxmax().date() if len(por_dia) else pd.Timestamp("2008-08-09").date()
    dia_alarme = st.date_input("Escolhe um dia (começa no dia com mais alarmes)", dia_default, key="dia_alarme",
                               min_value=q15.index.min().date(), max_value=q15.index.max().date(), format="DD/MM/YYYY")
    q = q15.loc[str(dia_alarme)]
    a = alarmes.loc[str(dia_alarme)] if len(alarmes) else alarmes
    fig = go.Figure()
    fig.add_scatter(x=q.index, y=q.values, name="consumo (média de 15 min)", line=dict(color=AZUL, width=2),
                    fill="tozeroy", fillcolor="rgba(47,107,79,0.10)", hovertemplate="%{x|%Hh%M}<br>%{y:.2f} kW<extra></extra>")
    fig.add_scatter(x=a.index, y=q15.reindex(a.index), mode="markers", name="alarme",
                    marker=dict(color=BORDO, size=12, line=dict(width=2, color="white")),
                    hovertemplate="alarme às %{x|%Hh%M}<br>%{y:.2f} kW<extra></extra>")
    fig.update_layout(yaxis_title="Consumo (kW)", legend=dict(orientation="h", y=1.1))
    mostrar(fig, 320)
    if len(a) == 0:
        st.info("Neste dia não houve alarmes com estas regras.")
    else:
        frases = []
        for t in a.index[:8]:
            agora = q15.loc[t]
            antes = q15.loc[t - pd.Timedelta(hours=horas): t - pd.Timedelta(minutes=15)].mean()
            comparacao = (f"{agora / antes:.0f} vezes mais".replace(".", ",") if agora > antes
                          else "muito menos")
            frases.append(f"- **{t:%Hh%M}:** a casa gastou {num(agora, 2)} kW, quando "
                          f"{NAS[horas]} "
                          f"gastava em média {num(antes, 2)} kW ({comparacao}).")
        if len(a) > 8:
            frases.append(f"- … e mais {len(a) - 8} alarme(s) neste dia.")
        st.markdown("\n".join(frases))

    avaliados = ler_output("4_2_alarmes_avaliados.csv", parse_dates=["instante"])
    if avaliados is not None:
        with st.expander("Exemplos: 5 alarmes verificados um a um na Parte IV"):
            tabela = pd.DataFrame({"quando": avaliados["instante"].dt.strftime("%d/%m/%Y %Hh%M"),
                                   "o que aconteceu": avaliados["o_que_aconteceu"],
                                   "real ou falso?": avaliados["avaliacao"]})
            st.dataframe(tabela, hide_index=True)
            st.caption("Verificados comparando com as 24 horas anteriores e sensibilidade «sensível» (limiar 4). Os falsos acontecem quando o dia anterior "
                       "foi muito calmo: a rotina normal parece então um consumo anormal.")

    # ---------------- 3. Replay do fluxo (fechado por defeito) ----------------
    with st.expander("Ver o fluxo de leituras minuto a minuto (replay)"):
        c = st.columns([1, 2])
        dia = c[0].date_input("Dia", pd.Timestamp("2008-08-05").date(), key="dia_replay", format="DD/MM/YYYY",
                              min_value=q15.index.min().date(), max_value=q15.index.max().date())
        h_ini, h_fim = c[1].slider("Horas a mostrar", 0, 24, (11, 14) if str(dia) == "2008-08-05" else (0, 24),
                                   key=f"horas_{dia}", format="%dh")
        with st.spinner("A processar o fluxo leitura a leitura (só na primeira vez)..."):
            r = replay_completo().loc[str(dia)]
        d0 = pd.Timestamp(dia)
        r = r.loc[d0 + pd.Timedelta(hours=h_ini): d0 + pd.Timedelta(hours=h_fim) - pd.Timedelta(minutes=1)]
        if r.empty:
            st.info("Não há leituras neste dia.")
        else:
            fig = go.Figure()
            fig.add_scatter(x=r.index, y=r["kW"], name="leitura a cada minuto", mode="lines",
                            line=dict(color="rgba(0,0,0,0)"), fill="tozeroy", fillcolor="rgba(207,198,178,0.55)",
                            hovertemplate="%{y:.2f} kW")
            linhas = [("welford", "normal da casa", "#7a6f5c", dict(width=2, dash="dot")),
                      ("ewma", "consumo agora", AZUL, dict(width=3))]
            for col, nome, cor, estilo in linhas:
                fig.add_scatter(x=r.index, y=r[col], name=nome, line=dict(color=cor, **estilo),
                                hovertemplate="%{y:.2f} kW")
                fig.add_annotation(x=r.index[-1], y=r[col].iloc[-1], text=f"<b>{nome}</b>", showarrow=False,
                                   xanchor="left", xshift=6, font=dict(color=cor, size=12))
            if str(dia) == "2008-08-05" and h_ini <= 11 and h_fim >= 13:
                t = d0 + pd.Timedelta("11:55:00")
                fig.add_vline(x=t, line_dash="dot", line_color="#7a6f5c")
                fig.add_annotation(x=t, y=1, yref="paper", text="11h55: a casa fica vazia", showarrow=False,
                                   xanchor="left", xshift=6, font=dict(color="#7a6f5c", size=12))
            fig.update_layout(yaxis_title="Consumo (kW)", showlegend=False, margin=dict(r=150))
            mostrar(fig, 360)
            st.caption("Bege = leitura do contador a cada minuto. Verde = consumo atual sem os saltos de minuto a "
                       "minuto (EWMA). Pontilhado = consumo normal da casa, com todas as leituras até esse momento "
                       "(Welford). Ambas são atualizadas a cada leitura que chega.")
    rodape()


# ----------------------------------------------------------------------------------------------
# Navegação (menu no topo, como num website)
# ----------------------------------------------------------------------------------------------
PAGINAS = {
    "inicio": st.Page(pagina_inicio, title="Início", icon=":material/home:", default=True),
    "visao": st.Page(pagina_visao, title="Visão geral", icon=":material/fact_check:"),
    "padroes": st.Page(pagina_padroes, title="Padrões", icon=":material/insights:"),
    "previsao": st.Page(pagina_previsao, title="Previsão", icon=":material/trending_up:"),
    "monitor": st.Page(pagina_monitorizacao, title="Monitorização", icon=":material/monitor_heart:"),
}
st.navigation(list(PAGINAS.values()), position="top").run()