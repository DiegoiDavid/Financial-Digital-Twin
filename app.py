"""Frontend Streamlit del Digital Twin financiero (versión Claude).

Ejecutar:  streamlit run app.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import db
from monitor import ui as monitor_ui
from sim import ui as sim_ui


def md(texto: str) -> str:
    return texto.replace("$", r"\$")


# La IA es opcional: si falta la librería o la llave, el dashboard igual funciona.
try:
    from ai import assistant
    from ai import llm_claude as llm  # <- para Claude: from ai import llm_claude as llm
    IA_ERROR = None
except Exception as e:  # noqa: BLE001
    assistant = llm = None
    IA_ERROR = f"{type(e).__name__}: {e}"

st.set_page_config(page_title="Digital Twin Financiero", page_icon="💳", layout="wide")

# ---------------- Estilos ----------------
AZUL = "#1464A5"
NAVY = "#072146"
AQUA = "#2DCCCD"
VERDE = "#1B9E77"
ROJO = "#D1495B"

st.markdown(
    f"""
    <style>
    #MainMenu, footer {{visibility: hidden;}}
    .block-container {{padding-top: 1.5rem; padding-bottom: 2rem;}}

    /* Banner superior */
    .hero {{
        background: linear-gradient(120deg, {NAVY} 0%, {AZUL} 70%, {AQUA} 130%);
        padding: 1.6rem 2rem; border-radius: 18px; color: white; margin-bottom: 1.2rem;
        box-shadow: 0 6px 18px rgba(7, 33, 70, 0.25);
    }}
    .hero h1 {{margin: 0; font-size: 2rem; color: white;}}
    .hero p {{margin: .3rem 0 0 0; opacity: .85; font-size: 1rem;}}

    /* Tarjetas de KPIs */
    [data-testid="stMetric"] {{
        background: white; border: 1px solid #E3EAF2; border-radius: 16px;
        padding: 1rem 1.2rem; box-shadow: 0 2px 10px rgba(7, 33, 70, 0.06);
        min-height: 140px;
    }}
    [data-testid="stMetricLabel"] {{color: #5B6B82; font-weight: 600;}}
    [data-testid="stMetricValue"] {{color: {NAVY}; font-weight: 700;}}

    /* Contenedores con borde (cards) */
    [data-testid="stVerticalBlockBorderWrapper"] {{border-radius: 16px;}}

    /* Pestañas */
    .stTabs [data-baseweb="tab-list"] {{gap: 8px;}}
    .stTabs [data-baseweb="tab"] {{
        background: #EEF3F9; border-radius: 10px 10px 0 0; padding: 8px 18px; font-weight: 600;
    }}
    .stTabs [aria-selected="true"] {{background: {AZUL}; color: white;}}

    /* Botones */
    .stButton > button {{border-radius: 12px; font-weight: 600;}}

    /* Etiqueta de estado de salud */
    .badge {{
        display: inline-block; padding: .35rem .9rem; border-radius: 999px;
        font-weight: 700; font-size: .9rem; color: white;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_con():
    return db.get_connection()


try:
    con = get_con()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

users = db.get_user_ids(con)

# ---------------- Barra lateral ----------------
with st.sidebar:
    st.title("💳 Digital Twin")
    st.caption("Analizador financiero · Arquitectura Medallion + IA")
    user = st.selectbox("Usuario", users)
    st.divider()
    if llm:
        st.caption(f"IA activa: **{llm.NAME}** ({getattr(llm, 'MODEL', '')})")
    else:
        st.caption("IA: **desactivada**")
    st.caption(f"Datos: `{db.TABLE_NAME}`")
    st.caption(f"Ejecución: `{db.source_label()}`")
    if st.button("🧹 Limpiar chat", use_container_width=True):
        st.session_state.chat = []
        st.rerun()

# ---------------- Datos del usuario ----------------
hist = db.get_user_history(con, user)
if hist.empty:
    st.warning("Este usuario no tiene datos.")
    st.stop()
hist["mes"] = hist["mes"].astype(str)

con_ing = hist[hist["total_ingresos"] > 0]   # meses con ingreso registrado
n_sin_ing = int((hist["total_ingresos"] == 0).sum())
ing_c, egr_c = con_ing["total_ingresos"].sum(), con_ing["total_egresos"].sum()
tasa_ahorro = (ing_c - egr_c) / ing_c if ing_c > 0 else None
ratio = egr_c / ing_c * 100 if ing_c > 0 else None   # ratio de gasto (%) en meses con ingreso
datos_ok = ratio is not None and len(con_ing) >= 3

if ratio is None or len(con_ing) < 3:
    estado, color_estado = "Datos insuficientes", "#7A8699"
elif ratio > 100:
    estado, color_estado = "Gasto alto", ROJO
elif ratio > 85:
    estado, color_estado = "Ajustado", "#E0A100"
else:
    estado, color_estado = "Saludable", VERDE

# ---------------- Encabezado ----------------
st.markdown(
    f'<div class="hero"><h1>Tu situación financiera</h1>'
    f'<p>Usuario <b>{user}</b> · {len(hist)} meses analizados · '
    f'<span class="badge" style="background:{color_estado};">{estado}</span></p></div>',
    unsafe_allow_html=True,
)

tab_resumen, tab_sim, tab_reco, tab_chat, tab_mon = st.tabs(
    ["📊 Resumen", "🔮 Simulador", "🎯 Recomendaciones", "💬 Pregúntale a tus datos", "📡 Monitoreo"]
)

# =============== TAB 1: RESUMEN ===============
with tab_resumen:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Ingreso promedio",
        "n/d" if con_ing.empty else f"${con_ing['total_ingresos'].mean():,.0f}",
        help="Promedio de los meses con ingreso registrado.",
    )
    c2.metric("Gasto promedio", f"${hist['total_egresos'].mean():,.0f}")
    c3.metric(
        "Tasa de ahorro",
        "n/d" if not datos_ok else f"{tasa_ahorro:.1%}",
        help="(ingresos - egresos) / ingresos, solo meses con ingreso registrado.",
    )
    if not datos_ok:
        c4.metric("Ratio de gasto", "n/d")
    else:
        c4.metric(
            "Ratio de gasto",
            f"{ratio:,.0f}%",
            delta="Alto" if ratio > 100 else ("Ajustado" if ratio > 85 else "Saludable"),
            delta_color="inverse" if ratio > 85 else "normal",
            help="Egresos / ingresos. 100% = gastó todo lo que ganó.",
        )

    if n_sin_ing:
        st.info(
            f"{n_sin_ing} de {len(hist)} meses sin ingreso registrado: se excluyen de la tasa de ahorro, "
            "el ratio y el ingreso promedio (son datos incompletos, no 'cero ingresos')."
        )

    layout_base = dict(
        height=340,
        margin=dict(l=10, r=10, t=80, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_bar(x=hist["mes"], y=hist["total_ingresos"], name="Ingresos", marker_color=VERDE)
            fig.add_bar(x=hist["mes"], y=hist["total_egresos"], name="Egresos", marker_color=ROJO)
            fig.update_layout(title="Ingresos vs. egresos", barmode="group", **layout_base)
            st.plotly_chart(fig, use_container_width=True)
    with g2:
        with st.container(border=True):
            ratio_mes = (hist["total_egresos"] / hist["total_ingresos"] * 100).where(hist["total_ingresos"] > 0)
            fig2 = go.Figure()
            fig2.add_scatter(x=hist["mes"], y=ratio_mes, mode="lines+markers",
                             name="Ratio de gasto %", line=dict(color=AZUL, width=3),
                             marker=dict(size=8))
            fig2.add_hline(y=100, line_dash="dash", line_color=ROJO,
                           annotation_text="Gasto = ingreso", annotation_font_color=ROJO)
            fig2.update_layout(title="Ratio de gasto (% egresos / ingresos)", **layout_base)
            st.plotly_chart(fig2, use_container_width=True)

# =============== TAB 2: SIMULADOR ===============
with tab_sim:
    sim_ui.render(
        hist, user, llm=llm,
        colores=dict(azul=AZUL, navy=NAVY, aqua=AQUA, verde=VERDE, rojo=ROJO),
    )

# =============== TAB 3: RECOMENDACIONES ===============
with tab_reco:
    if "reco" not in st.session_state:
        st.session_state.reco = {}

    if assistant is None:
        st.warning(
            "La IA no está disponible todavía. Revisa que hayas corrido `pip install -r requirements.txt` "
            f"y que exista tu `.env` con ANTHROPIC_API_KEY.  (Detalle: {IA_ERROR})"
        )
    else:
        st.write("La IA analiza el historial del usuario y sugiere acciones concretas.")
        if st.button("✨ Dame recomendaciones para este usuario", type="primary"):
            with st.spinner("Analizando patrones..."):
                st.session_state.reco[user] = assistant.recommend(user, con, llm.generate, provider=llm.NAME)
        r = st.session_state.reco.get(user)  # se conserva aunque uses el chat después
        if r:
            with st.container(border=True):
                if r.error and not r.answer:
                    st.error(r.error)
                else:
                    st.markdown(md(r.answer))
                    st.caption(f"Fuente: {r.source}")

# =============== TAB 4: CHAT ===============
with tab_chat:
    if assistant is None:
        st.warning("El chat necesita la IA activa. Revisa tu `.env` y las dependencias.")
    else:
        EJEMPLOS = [
            "¿Cuál usuario tiene mayor capacidad de ahorro promedio?",
            "¿Cuántos usuario-mes tienen ratio de gasto mayor a 100%?",
            "¿Cuál es el ingreso promedio por mes de todos los usuarios?",
            f"¿Cómo le ha ido al usuario {user} en ahorro mes a mes?",
        ]

        if "chat" not in st.session_state:
            st.session_state.chat = []

        st.caption("Prueba con una pregunta de ejemplo o escribe la tuya:")
        cols = st.columns(len(EJEMPLOS))
        clicked = None
        for col, ej in zip(cols, EJEMPLOS):
            if col.button(ej, use_container_width=True):
                clicked = ej

        typed = st.chat_input("Escribe tu pregunta en español...")
        question = clicked or typed

        if question:
            with st.spinner("Pensando..."):
                res = assistant.ask(question, con, llm.generate)
            st.session_state.chat.append({"q": question, "res": res})

        for item in st.session_state.chat:
            res = item["res"]
            with st.chat_message("user"):
                st.write(item["q"])
            with st.chat_message("assistant"):
                if res.error and not res.answer:
                    st.error(res.error)
                else:
                    st.markdown(md(res.answer))
                if isinstance(res.data, pd.DataFrame) and not res.data.empty:
                    st.dataframe(res.data, use_container_width=True, hide_index=True)
                if res.sql:
                    with st.expander("Ver SQL generado"):
                        st.code(res.sql, language="sql")

# =============== TAB 5: MONITOREO ===============
with tab_mon:
    monitor_ui.render(con, db, colores=dict(azul=AZUL, verde=VERDE, rojo=ROJO))