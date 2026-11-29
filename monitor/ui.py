"""Pestaña "Monitoreo" del Digital Twin (Streamlit).

Uso desde app.py:
    from monitor import ui as monitor_ui
    with tab_mon:
        monitor_ui.render(con, db)
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from monitor import checks, telemetry

COLORES = {"azul": "#1464A5", "verde": "#1B9E77", "rojo": "#D1495B", "gris": "#7A8699"}


def _md(texto: str) -> str:
    return texto.replace("$", r"\$")


def _layout(titulo: str, alto: int = 360) -> dict:
    return dict(
        title=titulo, height=alto,
        margin=dict(l=10, r=10, t=60, b=90),
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )


def _fig_embudo(corrida: dict, c: dict) -> go.Figure:
    capas = ["Bronze", "Silver", "Gold"]
    valores = [corrida.get("bronze"), corrida.get("silver"), corrida.get("gold")]
    fig = go.Figure()
    fig.add_bar(x=capas, y=valores, marker_color=[c["gris"], c["azul"], c["verde"]],
                text=[f"{v:,}" if isinstance(v, (int, float)) else "n/d" for v in valores],
                textposition="outside", showlegend=False)
    fig.update_layout(**_layout("Registros por capa (última corrida)", 330))
    fig.update_layout(margin=dict(l=10, r=10, t=60, b=10))
    fig.update_yaxes(title_text="Registros")
    return fig


def _fig_latencia(llamadas: list[dict], c: dict) -> go.Figure:
    idx = list(range(1, len(llamadas) + 1))
    ok = [f.get("latencia_ms") if f.get("ok") else None for f in llamadas]
    err = [f.get("latencia_ms") if not f.get("ok") else None for f in llamadas]
    fig = go.Figure()
    fig.add_scatter(x=idx, y=ok, mode="lines+markers", name="Exitosa", line=dict(color=c["azul"], width=2))
    fig.add_scatter(x=idx, y=err, mode="markers", name="Con error",
                    marker=dict(color=c["rojo"], size=11, symbol="x"))
    fig.update_layout(**_layout("Latencia por llamada a la IA"))
    fig.update_xaxes(title_text="Llamada #")
    fig.update_yaxes(title_text="ms")
    return fig


def render(con, db, colores: dict | None = None) -> None:
    c = {**COLORES, **(colores or {})}

    df = con.execute(f"SELECT * FROM {db.TABLE_NAME}").df()
    reglas = checks.reglas_gold(df)
    archivos = db.find_parquet_files()
    dias = checks.edad_dias(archivos)
    est_cal, est_fre = checks.estado_general(reglas), checks.estado_frescura(dias)
    llamadas = telemetry.leer(telemetry.IA_LOG)
    ia = telemetry.resumen_ia(llamadas)
    corridas = telemetry.leer(telemetry.PIPELINE_LOG)
    manifest = checks.ultimo_manifest(db.GOLD_DIR, db.TABLE_NAME)

    st.write("Estado del pipeline, de la calidad del dato y de la IA, leído de los datos Gold y de los logs locales.")

    # --- Semáforos ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Calidad de datos", f"{checks.ICONO[est_cal]} {checks.resumen_estado(reglas)}",
              help="Reglas de calidad evaluadas en vivo sobre la capa Gold.")
    k2.metric("Frescura del dato", f"{checks.ICONO[est_fre]} {checks.texto_edad(dias)}",
              help="Tiempo desde la última modificación de los parquet de Gold. SLA: verde hasta 7 días, "
                   "amarillo hasta 30, rojo después.")
    if ia["n"]:
        est_ia = checks.OK if ia["ok_pct"] >= 0.95 else checks.WARN if ia["ok_pct"] >= 0.7 else checks.ERROR
        k3.metric("IA (Claude)", f"{checks.ICONO[est_ia]} {ia['ok_pct']:.0%} éxito",
                  help=f"{ia['ok']} de {ia['n']} llamadas exitosas.")
    else:
        k3.metric("IA (Claude)", "Sin llamadas", help="Todavía no hay llamadas registradas.")
    k4.metric("Filas en Gold", f"{len(df):,}", help=f"Tabla {db.TABLE_NAME}.")

    # --- Pipeline ---
    st.subheader("⚙️ Pipeline")
    p1, p2 = st.columns([1, 1])
    with p1, st.container(border=True):
        st.markdown("**Última ejecución (manifest)**")
        if manifest:
            filas = [(k, ", ".join(map(str, v)) if isinstance(v, list) else str(v)) for k, v in manifest.items()]
            st.dataframe(pd.DataFrame(filas, columns=["Campo", "Valor"]), use_container_width=True, hide_index=True)
        else:
            st.caption(f"Sin `_manifest.json` para esta ejecución (`{db.source_label()}`). "
                       f"{len(archivos)} archivo(s) parquet.")
    with p2, st.container(border=True):
        if corridas:
            st.plotly_chart(_fig_embudo(corridas[-1], c), use_container_width=True)
            u = corridas[-1]
            st.caption(f"Advertencias: {u.get('advertencias', 0)} · Errores críticos: {u.get('errores_criticos', 0)}")
        else:
            st.markdown("**Embudo por capa**")
            st.caption("Aún no hay corridas registradas. Agrega al final de tu pipeline:")
            st.code("from monitor.telemetry import registrar_corrida_pipeline\n"
                    "registrar_corrida_pipeline(bronze=800, silver=760, gold=336, advertencias=2)",
                    language="python")

    # --- Calidad ---
    st.subheader("✅ Calidad de datos (Gold)")
    with st.container(border=True):
        tabla = pd.DataFrame([{"": checks.ICONO[r.estado], "Regla": r.nombre,
                               "Resultado": r.valor, "Qué significa": r.detalle} for r in reglas])
        st.dataframe(tabla, use_container_width=True, hide_index=True)

    # --- IA ---
    st.subheader("🤖 Salud de la IA")
    if not ia["n"]:
        st.info("Aún no hay llamadas registradas. Usa el chat, las recomendaciones o el simulador y regresa aquí.")
    else:
        a, b, c3, d = st.columns(4)
        a.metric("Llamadas", f"{ia['n']:,}")
        b.metric("Latencia mediana", "n/d" if ia["p50"] is None else f"{ia['p50'] / 1000:.1f} s")
        c3.metric("Latencia p95", "n/d" if ia["p95"] is None else f"{ia['p95'] / 1000:.1f} s",
                  help="El 95% de las llamadas tardó menos que esto.")
        d.metric("Tokens (entrada / salida)", f"{ia['tokens_in']:,} / {ia['tokens_out']:,}")
        costo = telemetry.costo_estimado_usd(ia)
        if costo is not None:
            st.caption(_md(f"Costo estimado: **${costo:,.4f} USD** (con los precios de tu .env)."))
        else:
            st.caption("Para ver el costo estimado define PRECIO_ENTRADA_USD_POR_MTOK y "
                       "PRECIO_SALIDA_USD_POR_MTOK en tu .env.")
        with st.container(border=True):
            st.plotly_chart(_fig_latencia(llamadas[-100:], c), use_container_width=True)
        if ia["errores"]:
            st.markdown("**Errores recientes**")
            st.dataframe(pd.DataFrame(ia["errores"])[["ts", "modelo", "intentos", "error"]],
                         use_container_width=True, hide_index=True)

    st.caption("Monitoreo basado en logs locales (`logs/*.jsonl`) y en reglas calculadas sobre Gold; "
               "no hay orquestador externo.")