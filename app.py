"""Frontend Streamlit del Digital Twin financiero (versión Gemini).

Ejecutar:  streamlit run app.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import db

# La IA es opcional: si falta la librería o la llave, el dashboard igual funciona.
try:
    from ai import assistant
    from ai import llm_gemini as llm  # <- para Claude: from ai import llm_claude as llm
    IA_ERROR = None
except Exception as e:  # noqa: BLE001
    assistant = llm = None
    IA_ERROR = f"{type(e).__name__}: {e}"

st.set_page_config(page_title="Digital Twin Financiero", page_icon="💳", layout="wide")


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
    if st.button("🧹 Limpiar chat"):
        st.session_state.chat = []
        st.rerun()

st.title("Tu situación financiera")

# ---------------- Indicadores ----------------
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

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Ingreso promedio",
    "n/d" if con_ing.empty else f"${con_ing['total_ingresos'].mean():,.0f}",
    help="Promedio de los meses con ingreso registrado.",
)
c2.metric("Gasto promedio", f"${hist['total_egresos'].mean():,.0f}")
c3.metric(
    "Tasa de ahorro",
    "n/d" if tasa_ahorro is None else f"{tasa_ahorro:.1%}",
    help="(ingresos - egresos) / ingresos, solo meses con ingreso registrado.",
)
if ratio is None:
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

g1, g2 = st.columns(2)
with g1:
    fig = go.Figure()
    fig.add_bar(x=hist["mes"], y=hist["total_ingresos"], name="Ingresos", marker_color="#2e7d32")
    fig.add_bar(x=hist["mes"], y=hist["total_egresos"], name="Egresos", marker_color="#c62828")
    fig.update_layout(title="Ingresos vs. egresos", barmode="group", height=320,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
with g2:
    ratio_mes = (hist["total_egresos"] / hist["total_ingresos"] * 100).where(hist["total_ingresos"] > 0)
    fig2 = go.Figure()
    fig2.add_scatter(x=hist["mes"], y=ratio_mes, mode="lines+markers",
                     name="Ratio de gasto %", line=dict(color="#1565c0"))
    fig2.add_hline(y=100, line_dash="dash", annotation_text="Gasto = ingreso")
    fig2.update_layout(title="Ratio de gasto (% egresos / ingresos)", height=320,
                       margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig2, use_container_width=True)

# ---------------- Recomendaciones (botón seguro para la demo) ----------------
st.subheader("🎯 Recomendaciones")
if "reco" not in st.session_state:
    st.session_state.reco = {}

if assistant is None:
    st.warning(
        "La IA no está disponible todavía. Revisa que hayas corrido `pip install -r requirements.txt` "
        f"y que exista tu `.env` con GOOGLE_API_KEY.  (Detalle: {IA_ERROR})"
    )
else:
    if st.button("Dame recomendaciones para este usuario", type="primary"):
        with st.spinner("Analizando patrones..."):
            st.session_state.reco[user] = assistant.recommend(user, con, llm.generate, provider=llm.NAME)
    r = st.session_state.reco.get(user)  # se conserva aunque uses el chat después
    if r:
        if r.error and not r.answer:
            st.error(r.error)
        else:
            st.markdown(r.answer)
            st.caption(f"Fuente: {r.source}")

    # ---------------- Chat ----------------
    st.subheader("💬 Pregúntale a tus datos")

    EJEMPLOS = [
        "¿Cuál usuario tiene mayor capacidad de ahorro promedio?",
        "¿Cuántos usuario-mes tienen ratio de gasto mayor a 100%?",
        "¿Cuál es el ingreso promedio por mes de todos los usuarios?",
        f"¿Cómo le ha ido al usuario {user} en ahorro mes a mes?",
    ]

    if "chat" not in st.session_state:
        st.session_state.chat = []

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
                st.markdown(res.answer)
            if isinstance(res.data, pd.DataFrame) and not res.data.empty:
                st.dataframe(res.data, use_container_width=True, hide_index=True)
            if res.sql:
                with st.expander("Ver SQL generado"):
                    st.code(res.sql, language="sql")
