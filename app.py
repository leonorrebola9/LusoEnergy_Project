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

# Tema roxo: o Streamlit lê-o de .streamlit/config.toml. Se não existir, é criado aqui
# (fica ativo a partir da próxima vez que o dashboard for aberto).
TEMA = """[theme]
base = "light"
primaryColor = "#7c3aed"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f3edff"
textColor = "#1e1530"
font = "sans serif"
"""
_cfg = Path.cwd() / ".streamlit" / "config.toml"
if not _cfg.exists():
    try:
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(TEMA, encoding="utf-8")
    except OSError:
        pass

st.set_page_config(page_title="LusoEnergia — Consumo da habitação", page_icon="", layout="wide",
                   initial_sidebar_state="collapsed")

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
/* Fundo claro sempre, mesmo que o browser/Streamlit esteja em modo escuro */
.stApp, [data-testid="stHeader"] {background: #ffffff !important; color: #1e1530 !important;}
.stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] * {color: #1e1530;}
[data-testid="stCaptionContainer"] p, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: #6b5b8a !important;}
[data-testid="stSidebar"] * {color: #1e1530;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] > div, .stDateInput input, .stSelectbox div[role="combobox"] {
    background: #f7f3ff !important; color: #1e1530 !important; border-color: #e2d8fb !important;}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="calendar"] {background: #ffffff !important; color: #1e1530 !important;}
[data-testid="stExpander"] details {background: #ffffff; border-color: #e9e0fc;}
[data-testid="stExpander"] summary {color: #1e1530;}
[data-testid="stDataFrame"] {background: #ffffff;}
/* radio e slider em roxo */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {background: #ffffff !important; border: 2px solid #c4b5fd !important;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) > div:first-child {background: #7c3aed !important; border-color: #7c3aed !important;}
[data-testid="stSlider"] [role="slider"] {background: #7c3aed !important; box-shadow: none !important;}
[data-testid="stSliderThumbValue"] {color: #7c3aed !important;}
hr {border-color: #e2d8fb !important;}
.block-container {padding-top: 3.5rem; max-width: 1300px;}
h2, h3 {font-weight: 650; letter-spacing: -0.01em;}
[data-testid="stMetric"] {background: #f7f3ff; border: 1px solid #e9e0fc; border-left: 4px solid #7c3aed; border-radius: 12px; padding: 14px 18px;}
[data-testid="stMetricLabel"] p {color: #6b5b8a; font-size: 0.85rem;}
[data-testid="stMetricValue"] {font-weight: 650; color: #3b0f7a;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #f3edff 0%, #faf7ff 100%);}
h2, h3 {color: #3b0f7a;}
.hero {background: linear-gradient(120deg, #3b0f7a 0%, #7c3aed 60%, #a78bfa 100%); box-shadow: 0 6px 18px rgba(124,58,237,0.25); color: white;
       border-radius: 14px; padding: 20px 26px; margin-bottom: 1.2rem;}
.hero h1, .hero h1 span {color: white !important; font-size: 1.6rem; margin: 0; padding: 0;}
.hero p {color: #ede5ff; margin: 4px 0 0 0;}
.hero.grande {padding: 34px 34px;}
.hero.grande h1 {font-size: 2.1rem;}
.hero.grande p {font-size: 1.05rem; max-width: 820px;}
.ideia {background: #faf7ff; border: 1px solid #e9e0fc; border-radius: 12px; padding: 14px 18px; margin: 0.4rem 0 1rem 0;}
.ideia b {color: #3b0f7a;}
.num {font-size: 2rem; font-weight: 700; color: #7c3aed; line-height: 1.1;}
.rodape {color: #8a7ca8; font-size: 0.8rem; text-align: center; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #ece4fb;}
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
                'Temperatura: Open-Meteo</div>', unsafe_allow_html=True)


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
EIXOS_PCA = {
    "PC1": ("Quanto se consome no dia", "← dias de pouco consumo  ·  dias de muito consumo →"),
    "PC2": ("Consumo de madrugada", "← madrugada calma  ·  madrugada com consumo →"),
    "PC3": ("Dia útil ou fim de semana", "← padrão de fim de semana  ·  padrão de dia útil →"),
}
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
                '<p>Dezoito meses de leituras ao minuto de uma habitação em Sceaux (França), transformados em '
                'respostas para a LusoEnergia - quanto e quando se consome no presente, no futuro e quando é '
                'que algo está fora do normal.''</p></div>', unsafe_allow_html=True)
    k = numeros_chave()
    prev = ler_output("3_previsoes.csv")

    st.subheader("O que descobrimos")
    c = st.columns(4)
    with c[0].container(border=True):
        st.markdown(f'<div class="num">−{100 * (1 - k["ver"] / k["inv"]):.0f} %</div>', unsafe_allow_html=True)
        st.markdown(f"**O verão consome muito menos.** {num(k['ver'])} kWh/dia no verão contra {num(k['inv'])} "
                    "no inverno. A maior parte da diferença está no consumo não submedido.")
    with c[1].container(border=True):
        st.markdown('<div class="num">25 dias</div>', unsafe_allow_html=True)
        st.markdown(f"**Casa vazia em agosto de 2008.** O consumo cai para {num(k['aus'])} kWh/dia, a cozinha "
                    "fica a zero e a rotina desaparece: muito provavelmente, férias.")
    with c[2].container(border=True):
        if prev is not None:
            mae_m = (prev["previsto"] - prev["real"]).abs().mean()
            mae_b = (prev["baseline"] - prev["real"]).abs().mean()
            st.markdown(f'<div class="num">{num(mae_m)} kWh</div>', unsafe_allow_html=True)
            st.markdown(f"**Erro médio a prever o dia seguinte**, contra {num(mae_b)} kWh de uma previsão "
                        "ingénua. Basta o contador geral, a temperatura e o calendário.")
        else:
            st.markdown("**Previsão:** corra o notebook da Parte III.")
    with c[3].container(border=True):
        z = zscores(24)
        n_dias = media_15min().index.normalize().nunique()
        st.markdown(f'<div class="num">≈{30.4 * (z.abs() > 5).sum() / n_dias:.0f} / mês</div>', unsafe_allow_html=True)
        st.markdown("**Alarmes recomendados para a sala de controlo**, com médias de 15 min, janela de 24 h "
                    "e limiar 5. Ao minuto seriam dezenas por dia.")

    st.subheader("Explorar")
    c = st.columns(4)
    descricoes = [
        ("visao", "Quanto se consome e quão completos estão os dados."),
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
    cabecalho("Visão geral e qualidade dos dados", "Quanto se consome e quão completos estão os dados.")
    ideia("<b>Em resumo:</b> os dados estão quase completos. Só uma pequena fração dos minutos falta, quase sempre "
          "em lacunas de 1 ou 2 minutos, que foram preenchidas. Os 4 dias com lacunas longas ficaram de fora das "
          "análises diárias.")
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
    ideia("<b>Como ler:</b> cada ponto é um dia. Os dias com um consumo parecido ao longo das 24 horas ficam "
          "perto uns dos outros. Os dois eixos resumem as 24 horas de cada dia em dois números (calculados com "
          "uma PCA na Parte II); por baixo do mapa explica-se o que quer dizer cada eixo. "
          "<b>Clica num ponto</b> para ver como foi esse dia.")
    c = st.columns(2)
    eixo_y = c[0].radio("Eixo vertical", ["PC2", "PC3"], horizontal=True, format_func=lambda e: EIXOS_PCA[e][0])
    cor = c[1].radio("Cor dos pontos", ["estação", "tipo de dia"], horizontal=True)

    scores["dia_txt"] = scores["dia"].dt.strftime("%d/%m/%Y")
    scores["kWh"] = energia_diaria().reindex(scores["dia"]).to_numpy()
    scores["casa vazia"] = scores["ausencia"].map({True: "sim", False: "não"})
    fig = px.scatter(scores, x="PC1", y=eixo_y, color="estacao" if cor == "estação" else "tipo_dia",
                     symbol="casa vazia", symbol_map={"não": "circle", "sim": "x"},
                     color_discrete_map={**COR_EST, "Dia útil": AZUL, "Fim de semana": LARANJA},
                     custom_data=["dia_txt"],
                     hover_data={"dia_txt": True, "tipo_dia": True, "estacao": True, "kWh": ":.1f",
                                 "PC1": False, eixo_y: False, "casa vazia": False},
                     labels={"dia_txt": "dia", "tipo_dia": "tipo de dia", "estacao": "estação",
                             "kWh": "consumo do dia (kWh)"})
    fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=1, color="white")))
    fig.update_layout(hovermode="closest", legend=dict(orientation="v", x=1.01, y=1, yanchor="top"),
                      xaxis_title=f"{EIXOS_PCA['PC1'][1]}  (PC1)", yaxis_title=f"{EIXOS_PCA[eixo_y][1]}  ({eixo_y})")
    evento = mostrar(fig, 520, clicavel=True, key="mapa_dias")

    # O que quer dizer cada eixo: o consumo médio dos dias nas pontas do eixo
    PONTAS = {"PC1": ("dias de muito consumo", "dias de pouco consumo"),
              "PC2": ("madrugada com consumo", "madrugada calma"),
              "PC3": ("padrão de dia útil", "padrão de fim de semana")}
    perfis = perfis_diarios().reindex(scores["dia"])
    st.markdown("**O que quer dizer cada eixo**")
    c = st.columns(2, gap="large")
    for col, pc in zip(c, ["PC1", eixo_y]):
        s = scores[pc].to_numpy()
        alto, baixo = s >= np.quantile(s, 0.9), s <= np.quantile(s, 0.1)
        nome_alto, nome_baixo = PONTAS[pc]
        fig = go.Figure()
        fig.add_scatter(x=list(range(24)), y=perfis.mean().values, name="média de todos os dias",
                        line=dict(color="#9a8fb3", width=1.5, dash="dot"))
        fig.add_scatter(x=list(range(24)), y=perfis[alto].mean().values, name=nome_alto,
                        line=dict(color=AZUL, width=3))
        fig.add_scatter(x=list(range(24)), y=perfis[baixo].mean().values, name=nome_baixo,
                        line=dict(color=LARANJA, width=3))
        fig.update_layout(yaxis_title="kW", xaxis_title="hora do dia", margin=dict(t=10, b=10, r=20),
                          legend=dict(orientation="h", yanchor="top", y=-0.3, x=0),   # legenda por baixo do gráfico
                          xaxis=dict(dtick=3, range=[0, 23], tickformatstops=[]))
        with col:
            st.markdown(f"{EIXOS_PCA[pc][0]} <span style='color:#8a7ca8'>({pc})</span>", unsafe_allow_html=True)
            mostrar(fig, 340)
    st.caption("Cada gráfico mostra o consumo médio, hora a hora, dos 10 % de dias em cada ponta do eixo. "
               "Ex.: os dias mais à direita no mapa consomem mais a todas as horas.")

    # O dia em que se clicou
    pontos = evento.selection.points if evento and evento.selection else []
    if pontos:
        dia = pd.Timestamp(pd.to_datetime(pontos[0]["customdata"][0], dayfirst=True))
        linha = scores.set_index("dia").loc[dia]
        st.markdown(f"**{dia:%d/%m/%Y} · {linha['tipo_dia']} · {linha['estacao']} · "
                    f"{num(linha['kWh'])} kWh no dia**")
        fig = go.Figure()
        fig.add_scatter(x=list(range(24)), y=perfis.mean().values, name="média de todos os dias",
                        line=dict(color="#9a8fb3", width=1.5, dash="dot"))
        fig.add_scatter(x=list(range(24)), y=perfis.loc[dia].values, name=f"{dia:%d/%m/%Y}",
                        line=dict(color=AZUL, width=3), fill="tozeroy", fillcolor="rgba(124,58,237,0.08)")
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
          "anterior. Os maiores erros são nas férias e no inverno, quando o consumo varia mais.")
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
    rodape()


# ----------------------------------------------------------------------------------------------
# 4. Monitorização
# ----------------------------------------------------------------------------------------------
def pagina_monitorizacao():
    cabecalho("Monitorização do fluxo", "Replay leitura a leitura e alarmes de consumo anormal.")
    ideia("<b>Como funciona:</b> a cada 15 minutos, compara-se o consumo com o das horas anteriores (z-score). "
          "Se for muito diferente, isto é, se |z| passar o limiar, há alarme. Muda a janela e o limiar e vê quantos "
          "alarmes o operador receberia. <b>Recomendação:</b> janela de 24 h e limiar 5, cerca de 7 alarmes por mês.")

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

    # Calendário: cada quadrado é um dia, a cor diz quantos alarmes houve nesse dia
    st.markdown("**Calendário dos alarmes**")
    por_dia = alarmes.groupby(alarmes.index.normalize()).size()
    dias = pd.date_range(q15.index.min().normalize(), q15.index.max().normalize(), freq="D")
    cal = pd.DataFrame({"n": por_dia.reindex(dias, fill_value=0)}, index=dias)
    cal.loc[~cal.index.isin(q15.index.normalize()), "n"] = np.nan          # dias sem leituras ficam em branco
    cal["semana"] = cal.index - pd.to_timedelta(cal.index.dayofweek, unit="D")
    cal["dia_sem"] = cal.index.dayofweek
    cal["txt"] = cal.index.strftime("%d/%m/%Y")
    grid = cal.pivot(index="dia_sem", columns="semana", values="n")
    txt = cal.pivot(index="dia_sem", columns="semana", values="txt")
    topo = max(3, int(np.nanmax(grid.values)) if np.isfinite(np.nanmax(grid.values)) else 3)
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=["seg", "ter", "qua", "qui", "sex", "sáb", "dom"],
        customdata=txt.values, zmin=0, zmax=topo, xgap=2, ygap=2,
        colorscale=[[0, "#f4f1f9"], [0.001, "#fbd3e4"], [0.35, "#f17aa9"], [1, "#a3124f"]],
        colorbar=dict(title="alarmes", thickness=10, len=0.9),
        hovertemplate="%{customdata}<br>%{z:.0f} alarme(s)<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    meses = pd.date_range(dias.min().to_period("M").to_timestamp(), dias.max(), freq="MS")
    fig.update_xaxes(showgrid=False, tickvals=meses,
                     ticktext=[MESES[m.month - 1] + (f"<br>{m.year}" if m.month in (1, 5) and (m.month == 1 or m == meses[0]) else "")
                               for m in meses])
    fig.update_layout(hovermode="closest")
    mostrar(fig, 260)
    st.caption("Cada quadrado é um dia; cinzento claro = sem alarmes, quanto mais rosa, mais alarmes. "
               "Muda a janela ou o limiar e vê o calendário a encher ou a esvaziar.")

    # Detalhe de um dia: escolhe-se por defeito o dia com mais alarmes
    dia_default = por_dia.idxmax().date() if len(por_dia) else pd.Timestamp("2008-08-31").date()
    dia_alarme = st.date_input("Ver um dia em detalhe", dia_default, key="dia_alarme",
                               min_value=q15.index.min().date(), max_value=q15.index.max().date())
    q = q15.loc[str(dia_alarme)]
    a = alarmes.loc[str(dia_alarme)] if len(alarmes) else alarmes
    fig = go.Figure()
    fig.add_scatter(x=q.index, y=q.values, name="média de 15 min", line=dict(color=AZUL, width=2),
                    fill="tozeroy", fillcolor="rgba(124,58,237,0.08)")
    fig.add_scatter(x=a.index, y=q15.reindex(a.index), mode="markers", name="alarme",
                    marker=dict(color=BORDO, size=12, line=dict(width=2, color="white")), customdata=a.values,
                    hovertemplate="%{x|%Hh%M}<br>%{y:.2f} kW<br>z = %{customdata:.1f}<extra></extra>")
    fig.update_layout(yaxis_title="Potência ativa (kW)", legend=dict(orientation="h", y=1.1))
    st.markdown(f"**{pd.Timestamp(dia_alarme):%d/%m/%Y}: {len(a)} alarme(s)**")
    mostrar(fig, 320)

    avaliados = ler_output("4_2_alarmes_avaliados.csv")
    if avaliados is not None:
        with st.expander("Os 5 alarmes avaliados na Parte IV (janela de 24 h, limiar 4)"):
            st.dataframe(avaliados, hide_index=True)

    st.subheader("Replay do fluxo: como as médias reagem a uma mudança")
    c = st.columns([1, 2])
    dia = c[0].date_input("Dia", pd.Timestamp("2008-08-05").date(), key="dia_replay",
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
        fig.add_scatter(x=r.index, y=r["kW"], name="leitura ao minuto", mode="lines",
                        line=dict(color="rgba(0,0,0,0)"), fill="tozeroy", fillcolor="rgba(196,189,211,0.45)",
                        hovertemplate="%{y:.2f} kW")
        fig.add_scatter(x=r.index, y=r["janela_60min"], name="janela de 60 min", line=dict(color=AZUL, width=3),
                        hovertemplate="%{y:.2f} kW")
        fig.add_scatter(x=r.index, y=r["ewma"], name="EWMA", line=dict(color=BORDO, width=3),
                        hovertemplate="%{y:.2f} kW")
        # nomes escritos no fim de cada linha, em vez de legenda
        cima = "ewma" if r["ewma"].iloc[-1] >= r["janela_60min"].iloc[-1] else "janela_60min"
        for col, nome, cor in [("janela_60min", "janela 60 min", AZUL), ("ewma", "EWMA", BORDO)]:
            fig.add_annotation(x=r.index[-1], y=r[col].iloc[-1], text=f"<b>{nome}</b>", showarrow=False,
                               xanchor="left", xshift=6, yshift=9 if col == cima else -9,
                               font=dict(color=cor, size=13))
        if str(dia) == "2008-08-05" and h_ini <= 11 and h_fim >= 13:
            t = d0 + pd.Timedelta("11:55:00")
            fig.add_vline(x=t, line_dash="dot", line_color="#6b5b8a")
            fig.add_annotation(x=t, y=1, yref="paper", text="11h55: a casa fica vazia", showarrow=False,
                               xanchor="left", xshift=6, font=dict(color="#6b5b8a", size=12))
        fig.update_layout(yaxis_title="Potência ativa (kW)", showlegend=False, margin=dict(r=110))
        mostrar(fig, 380)
        st.caption("Cinzento = o que o contador lê a cada minuto. Roxo = média dos últimos 60 minutos. "
                   "Rosa = EWMA, que dá mais peso às leituras recentes e por isso reage mais depressa. "
                   "Usa o slider das horas para fazer zoom.")
        c = st.columns(3)
        fmt = lambda v: f"{v:.2f} kW".replace(".", ",")
        c[0].metric("Média global até aqui (Welford)", fmt(r["welford"].iloc[-1]), border=True,
                    help="Média de todas as leituras desde o início do fluxo; muda muito devagar.")
        c[1].metric("Janela de 60 min no fim do período", fmt(r["janela_60min"].iloc[-1]), border=True)
        c[2].metric("EWMA no fim do período", fmt(r["ewma"].iloc[-1]), border=True)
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