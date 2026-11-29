"""Pestaña "Simulador" del Digital Twin (Streamlit).

Uso desde app.py:
    from sim import ui as sim_ui
    with tab_sim:
        sim_ui.render(hist, user, llm=llm)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from sim import montecarlo as mc

COLORES = {"azul": "#1464A5", "navy": "#072146", "aqua": "#2DCCCD", "verde": "#1B9E77", "rojo": "#D1495B", "gris": "#7A8699"}

TIPOS = [
    "💳 Contratar un crédito",
    "💼 Perder o cambiar de empleo",
    "🛒 Aumento de gastos",
    "📉 Recesión (más incertidumbre)",
]

SYSTEM_IA = (
    "Eres un asesor financiero claro y empático que habla español de México. "
    "Explicas los resultados de una simulación Monte Carlo a una persona sin conocimientos técnicos. "
    "Usa SOLO las cifras que te doy, no inventes datos. Responde en máximo 150 palabras, "
    "en 2 párrafos cortos, y termina con 2 acciones concretas en viñetas. "
    "Aclara en una frase que es una simulación orientativa y no asesoría financiera."
)


def _md(texto: str) -> str:
    """Escapa $ para que Streamlit no lo tome como fórmula."""
    return texto.replace("$", r"\$")


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _layout(c: dict, titulo: str, alto: int = 430) -> dict:
    return dict(
        title=titulo,
        height=alto,
        margin=dict(l=10, r=10, t=60, b=90),
        # La leyenda va ABAJO: arriba se encimaba con el título cuando tenía varias entradas.
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------
def _grafica_abanico(base: mc.Resultado, esc: mc.Resultado, c: dict, meta: float | None) -> tuple[go.Figure, bool]:
    """Regresa (figura, meta_visible). La meta solo se dibuja si está a un alcance razonable;
    si no, estiraría el eje y aplastaría las bandas."""
    x = list(range(0, esc.horizonte + 1))
    s0 = esc.escenario.saldo_inicial
    b = {p: np.r_[s0, v] for p, v in esc.bandas().items()}
    mediana_base = np.r_[s0, base.bandas()[50]]

    lo = min(0.0, float(b[10].min()), float(mediana_base.min()))
    hi = max(0.0, float(b[90].max()), float(mediana_base.max()))
    span = (hi - lo) or 1.0
    meta_visible = bool(meta) and meta <= hi + 0.6 * span
    techo = max(hi, meta) if meta_visible else hi

    fig = go.Figure()
    # Cada par (límite superior invisible + límite inferior con relleno) dibuja una banda.
    for sup, inf, nombre, alfa in ((90, 10, "Rango 80% (P10–P90)", 0.15), (75, 25, "Rango 50% (P25–P75)", 0.30)):
        fig.add_scatter(x=x, y=b[sup], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=b[inf], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor=_rgba(c["azul"], alfa), name=nombre, hoverinfo="skip")
    fig.add_scatter(x=x, y=mediana_base, mode="lines", name="Mediana situación actual",
                    line=dict(color=c["gris"], width=2, dash="dash"))
    fig.add_scatter(x=x, y=b[50], mode="lines", name="Mediana del escenario", line=dict(color=c["azul"], width=3))
    fig.add_hline(y=0, line_dash="dot", line_color=c["rojo"], annotation_text="Números rojos",
                  annotation_font_color=c["rojo"])
    if meta_visible:
        fig.add_hline(y=meta, line_dash="dash", line_color=c["verde"], annotation_text="Meta",
                      annotation_font_color=c["verde"])
    fig.update_layout(**_layout(c, "Saldo acumulado: miles de futuros posibles"))
    fig.update_xaxes(title_text="Mes")
    fig.update_yaxes(tickformat="$,.0f", range=[lo - 0.08 * span, techo + 0.08 * span])
    return fig, meta_visible


def _grafica_histograma(base: mc.Resultado, esc: mc.Resultado, c: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_histogram(x=base.saldo[:, -1], name="Situación actual", nbinsx=40, marker_color=c["gris"], opacity=0.55)
    fig.add_histogram(x=esc.saldo[:, -1], name="Escenario", nbinsx=40, marker_color=c["azul"], opacity=0.65)
    fig.add_vline(x=0, line_dash="dot", line_color=c["rojo"])
    fig.update_layout(barmode="overlay", **_layout(c, "Saldo al final del horizonte"))
    fig.update_xaxes(tickformat="$,.0f")
    fig.update_yaxes(title_text="Simulaciones")
    return fig


# ---------------------------------------------------------------------------
# Controles de cada escenario
# ---------------------------------------------------------------------------
def _controles_escenario(tipo: str, horizonte: int, base: dict) -> mc.Escenario:
    """Dibuja los controles del escenario elegido y arma el Escenario."""
    if tipo == TIPOS[0]:  # crédito
        a, b, c2, d = st.columns(4)
        monto = a.number_input("Monto del crédito ($)", min_value=1_000.0, max_value=5_000_000.0,
                               value=100_000.0, step=10_000.0, format="%.0f")
        tasa = b.slider("Tasa anual (%)", 0.0, 60.0, 18.0, 0.5)
        plazo = c2.slider("Plazo (meses)", 6, 120, 36, 6)
        inicio = d.slider("Empieza en el mes", 1, horizonte, 1)
        cuota = mc.cuota_credito(monto, tasa / 100, plazo)
        st.caption(_md(f"Cuota mensual estimada: **{mc.dinero(cuota)}** durante {plazo} meses."))
        return mc.Escenario(nombre="Crédito", cuota_credito=cuota, mes_inicio_credito=inicio,
                            plazo_credito=plazo, **base)

    if tipo == TIPOS[1]:  # empleo
        a, b, c2 = st.columns(3)
        inicio = a.slider("Mes del cambio", 1, horizonte, min(2, horizonte))
        sin = b.slider("Meses sin ingreso", 0, 12, 3)
        delta = c2.slider("Nuevo ingreso vs. actual (%)", -50, 50, 0, 5)
        return mc.Escenario(nombre="Cambio de empleo", mes_inicio_ingreso=inicio, meses_sin_ingreso=sin,
                            factor_ingreso=1 + delta / 100, **base)

    if tipo == TIPOS[2]:  # gastos
        a, b = st.columns(2)
        pct = a.slider("Aumento del gasto (%)", 0, 50, 15, 5)
        fijo = b.number_input("Gasto fijo extra al mes ($)", min_value=0.0, value=0.0, step=500.0, format="%.0f")
        return mc.Escenario(nombre="Aumento de gastos", gasto_extra_pct=pct / 100, gasto_extra_fijo=fijo, **base)

    a, b = st.columns(2)  # recesión
    vol = a.slider("Variabilidad vs. la histórica (x)", 1.0, 3.0, 2.0, 0.25)
    caida = b.slider("Caída del ingreso (%)", 0, 30, 10, 5)
    return mc.Escenario(nombre="Recesión", volatilidad=vol, factor_ingreso=1 - caida / 100, **base)


# ---------------------------------------------------------------------------
# Pestaña
# ---------------------------------------------------------------------------
def render(hist, user, llm=None, colores: dict | None = None) -> None:
    c = {**COLORES, **(colores or {})}
    perfil = mc.construir_perfil(hist)
    if perfil is None:
        st.info(f"Para simular se necesitan al menos {mc.MIN_MESES} meses con ingreso registrado. "
                "Este usuario no los tiene.")
        return

    st.write("Simula miles de futuros posibles a partir del comportamiento histórico del usuario "
             "y compara qué pasa si cambia algo en su vida financiera.")

    with st.container(border=True):
        a, b, c3 = st.columns(3)
        horizonte = a.selectbox("Horizonte", mc.HORIZONTES, format_func=lambda m: f"{m} meses")
        n_sim = b.select_slider("Simulaciones", options=[500, 1000, 2000, 5000], value=2000)
        saldo_ini = c3.number_input("Ahorro acumulado inicial ($)", min_value=0.0, value=0.0,
                                    step=1_000.0, format="%.0f")
        d, e = st.columns([2, 1])
        tipo = d.selectbox("Escenario", TIPOS)
        meta_sugerida = round(6 * perfil.egr_media, -2)   # fondo de emergencia: 6 meses de gasto
        meta = e.number_input("Meta de ahorro ($)", min_value=0.0, value=float(meta_sugerida),
                              step=5_000.0, format="%.0f",
                              help="Por defecto, 6 meses de gasto (fondo de emergencia). Pon 0 para quitarla.") or None
        base_kw = dict(saldo_inicial=saldo_ini, meta_ahorro=meta)
        escenario = _controles_escenario(tipo, horizonte, base_kw)

    base_res = mc.simular(perfil, mc.Escenario(**base_kw), horizonte, n_sim)
    esc_res = mc.simular(perfil, escenario, horizonte, n_sim)
    mb, me = base_res.metricas(), esc_res.metricas()

    st.caption(_md(f"Escenario: {escenario.describir()}."))

    # --- Tarjetas ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Prob. de números rojos", f"{me.prob_saldo_negativo:.0%}",
              delta=f"{(me.prob_saldo_negativo - mb.prob_saldo_negativo) * 100:+.1f} pp vs. actual",
              delta_color="inverse",
              help="Probabilidad de que el saldo acumulado caiga por debajo de cero en algún mes del horizonte.")
    k2.metric("Saldo final (caso típico)", mc.dinero(me.saldo_final_p50),
              delta=f"{me.saldo_final_p50 - mb.saldo_final_p50:+,.0f} vs. actual",
              help="Mediana de las simulaciones: la mitad de los futuros termina arriba y la mitad abajo.")
    k3.metric("Flujo mensual promedio", mc.dinero(me.flujo_medio),
              delta=f"{me.flujo_medio - mb.flujo_medio:+,.0f} vs. actual",
              help="Ingreso menos egreso, promediado sobre todas las simulaciones.")
    if me.prob_meta is None:
        k4.metric("Alcanzar la meta", "n/d", help="Define una meta de ahorro para ver esta métrica.")
    else:
        k4.metric("Alcanzar la meta", f"{me.prob_meta:.0%}",
                  delta=f"{(me.prob_meta - mb.prob_meta) * 100:+.1f} pp vs. actual",
                  help="Probabilidad de llegar a la meta antes de que termine el horizonte.")

    # --- Gráficas ---
    fig_abanico, meta_visible = _grafica_abanico(base_res, esc_res, c, meta)
    g1, g2 = st.columns([2, 1])
    with g1, st.container(border=True):
        st.plotly_chart(fig_abanico, use_container_width=True)
    with g2, st.container(border=True):
        st.plotly_chart(_grafica_histograma(base_res, esc_res, c), use_container_width=True)

    notas = [
        f"En el 10% de los casos más adversos, el saldo llega a caer hasta **{mc.dinero(me.peor_saldo_p10)}** "
        f"en algún momento. Rango del saldo final (P10–P90): {mc.dinero(me.saldo_final_p10)} a "
        f"{mc.dinero(me.saldo_final_p90)}."
    ]
    if meta and me.mes_meta_mediano:
        notas.append(f"En el caso típico, la meta de {mc.dinero(meta)} se alcanza en el mes {me.mes_meta_mediano:.0f}.")
    elif meta and not meta_visible:
        notas.append(f"La meta de {mc.dinero(meta)} no se dibuja porque queda muy lejos del rango simulado.")
    st.caption(_md(" ".join(notas)))

    # --- Explicación con IA ---
    st.subheader("🧠 Explicación con IA")
    if llm is None:
        st.caption("La IA no está activa: revisa tu `.env` para obtener una explicación en lenguaje natural.")
    else:
        firma = hashlib.md5(json.dumps(
            [user, asdict(escenario), horizonte, n_sim], sort_keys=True, default=str).encode()).hexdigest()
        cache = st.session_state.setdefault("sim_explicaciones", {})
        if st.button("Explícame este escenario", type="primary"):
            prompt = mc.resumen_texto(perfil, mb, me, escenario, horizonte)
            with st.spinner("Interpretando la simulación..."):
                try:
                    cache[firma] = ("ok", llm.generate(SYSTEM_IA, prompt))
                except Exception as exc:  # noqa: BLE001
                    cache[firma] = ("error", f"No pude generar la explicación: {exc}")
        estado = cache.get(firma)
        if estado:
            with st.container(border=True):
                if estado[0] == "ok":
                    st.markdown(_md(estado[1]))
                else:
                    st.error(estado[1])

    with st.expander("¿Cómo se calcula?"):
        st.markdown(_md(
            f"1. Del historial Gold del usuario se estima su **ingreso promedio ({mc.dinero(perfil.ing_media)})**, "
            f"su **gasto promedio ({mc.dinero(perfil.egr_media)})**, qué tanto varían mes a mes y cómo se mueven "
            "juntos.\n"
            f"2. Se simulan **{n_sim:,} futuros** de {horizonte} meses: cada mes, el ingreso y el gasto salen de "
            "una distribución normal con esas características.\n"
            "3. El escenario modifica esos supuestos (cuota de un crédito, meses sin ingreso, más gasto, más "
            "incertidumbre).\n"
            "4. Las bandas son percentiles: P50 es el caso típico, P10 el adverso y P90 el favorable.\n\n"
            "La situación actual y el escenario usan los mismos números aleatorios, así que la diferencia entre "
            "ambos se debe al escenario y no al azar. Es una simulación educativa con datos limitados, "
            "no una predicción ni asesoría financiera."
        ))