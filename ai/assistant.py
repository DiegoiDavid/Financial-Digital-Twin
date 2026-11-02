"""Lógica del asistente financiero (independiente del proveedor de IA).

Flujo chat:   pregunta en español -> SQL (LLM) -> DuckDB -> respuesta (LLM)
Flujo botón:  historial -> indicadores calculados en Python -> recomendaciones (LLM)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

import db

GenerateFn = Callable[[str, str], str]  # (system, prompt) -> texto

CACHE_DIR = db.BASE_DIR / "cache"  # respaldo de la última respuesta (por si falla internet/API en la expo)

SQL_SYSTEM = """Eres un experto en SQL (dialecto DuckDB) para un asistente financiero.
Convierte la pregunta del usuario en UNA sola consulta SELECT.

Tabla disponible: {table}
Columnas:
{schema}

Significado de las columnas:
- id_usuario: identificador del usuario
- mes: mes de la agregación (usuario-mes), formato yyyy-MM
- total_ingresos: suma de ingresos del mes
- total_egresos: suma de gastos del mes
- capacidad_ahorro: ingresos menos egresos del mes
- ratio_endeudamiento: RATIO DE GASTO = total_egresos / total_ingresos * 100 (100 = gastó lo mismo que ganó).
  OJO: vale 100 de relleno cuando total_ingresos = 0 (mes sin ingreso registrado, dato incompleto).

Reglas:
- Responde SOLO con el SQL, sin explicaciones ni bloques de markdown.
- Usa únicamente la tabla y columnas listadas. Nunca inventes columnas.
- Solo SELECT. Máximo una consulta.
- Si la pregunta menciona a un usuario, filtra por id_usuario.
- Al promediar o comparar ratio_endeudamiento, o al hablar de ahorro como proporción del ingreso,
  excluye los meses sin ingreso con WHERE total_ingresos > 0.
- Redondea cantidades de dinero a 2 decimales con ROUND.
- Si la pregunta no se puede responder con estos datos, responde exactamente: NO_SE_PUEDE
"""

ANSWER_SYSTEM = """Eres un asesor financiero amable que habla español de México.
Recibes la pregunta del usuario y el resultado de una consulta a sus datos.
Responde de forma clara y breve (máximo 6 líneas):
1. Responde directamente la pregunta usando SOLO los datos mostrados.
2. Cierra con 1 o 2 recomendaciones concretas y prácticas.
No inventes cifras que no estén en los datos. Montos en pesos mexicanos.
Nota: ratio_endeudamiento es el ratio de gasto (egresos/ingresos*100) y vale 100 de relleno
cuando el mes no tiene ingresos registrados; si ves meses con total_ingresos = 0, menciónalos
como dato incompleto, no como que el usuario no gana nada.
Son sugerencias orientativas, no asesoría financiera profesional."""

RECO_SYSTEM = """Eres un asistente de finanzas personales que habla español de México.
Recibes indicadores YA CALCULADOS de un usuario (no inventes cifras, usa solo los que se te dan).
Responde claro y breve, en Markdown, con EXACTAMENTE este formato:
**Diagnóstico:** 2 o 3 frases sobre su situación financiera.
**Alertas:** lista de 1 a 3 puntos de riesgo detectados.
**Recomendaciones:** exactamente 3 acciones concretas y realistas.
Si un indicador es null o hay meses sin ingreso registrado, menciónalo como dato incompleto,
no como que el usuario no gana nada. Montos en pesos mexicanos.
Son sugerencias orientativas, no asesoría financiera profesional."""


@dataclass
class Result:
    question: str
    sql: str | None = None
    data: pd.DataFrame | None = None
    answer: str = ""
    error: str | None = None
    source: str = ""
    steps: list[str] = field(default_factory=list)


def _clean_sql(text: str) -> str:
    text = re.sub(r"^```(?:sql)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _df_to_text(df: pd.DataFrame, max_rows: int = 40) -> str:
    if df.empty:
        return "(sin resultados)"
    shown = df.head(max_rows)
    extra = f"\n... ({len(df) - max_rows} filas más)" if len(df) > max_rows else ""
    return shown.to_csv(index=False) + extra


# ---------------------------------------------------------------------------
# Indicadores exactos (la IA no calcula nada, solo redacta)
# ---------------------------------------------------------------------------
def indicadores(hist: pd.DataFrame) -> dict:
    h = hist.sort_values("mes").reset_index(drop=True)
    con = h[h["total_ingresos"] > 0]          # meses con ingreso registrado
    sin = h[h["total_ingresos"] == 0]         # meses sin ingreso (dato incompleto)
    ing, egr = float(con["total_ingresos"].sum()), float(con["total_egresos"].sum())

    tendencia = None
    if len(con) >= 4:
        ult3 = con["capacidad_ahorro"].tail(3).mean()
        prev = con["capacidad_ahorro"].iloc[:-3].mean()
        tendencia = "mejorando" if ult3 > prev else "empeorando" if ult3 < prev else "estable"

    out = {
        "id_usuario": str(h["id_usuario"].iloc[0]),
        "meses_en_historial": int(len(h)),
        "meses_con_ingreso_registrado": int(len(con)),
        "meses_sin_ingreso_registrado": sin["mes"].astype(str).tolist(),
        "gasto_total_en_meses_sin_ingreso": round(float(sin["total_egresos"].sum()), 2),
        "ingresos_totales_meses_con_ingreso": round(ing, 2),
        "egresos_totales_meses_con_ingreso": round(egr, 2),
        "tasa_ahorro_pct": round((ing - egr) / ing * 100, 1) if ing > 0 else None,
        "ratio_gasto_promedio_pct": (
            round(float((con["total_egresos"] / con["total_ingresos"] * 100).mean()), 1)
            if len(con) else None
        ),
        "meses_en_rojo_con_ingreso": con.loc[con["capacidad_ahorro"] < 0, "mes"].astype(str).tolist(),
        "tendencia_ahorro": tendencia,
    }
    if len(con):
        peor, mejor = con.loc[con["capacidad_ahorro"].idxmin()], con.loc[con["capacidad_ahorro"].idxmax()]
        out["peor_mes"] = {"mes": str(peor["mes"]), "ahorro": round(float(peor["capacidad_ahorro"]), 2)}
        out["mejor_mes"] = {"mes": str(mejor["mes"]), "ahorro": round(float(mejor["capacidad_ahorro"]), 2)}
    return out


# ---------------------------------------------------------------------------
# Chat: pregunta libre
# ---------------------------------------------------------------------------
def ask(question: str, con, generate: GenerateFn, max_fix_attempts: int = 1) -> Result:
    """Pregunta libre en español sobre los datos de Gold."""
    res = Result(question=question)
    system = SQL_SYSTEM.format(table=db.TABLE_NAME, schema=db.get_schema_text(con))

    try:
        sql = _clean_sql(generate(system, question))
    except Exception as e:
        res.error = f"No pude contactar a la IA: {e}"
        return res

    if sql.upper().startswith("NO_SE_PUEDE"):
        res.answer = (
            "Con los datos que tengo (ingresos, egresos, ahorro y ratio de gasto "
            "por mes) no puedo responder eso. Prueba preguntando por alguno de esos temas."
        )
        return res

    # Ejecutar; si falla, un reintento pidiéndole a la IA que corrija
    last_err = None
    for attempt in range(max_fix_attempts + 1):
        try:
            res.data = db.run_query(con, sql)
            res.sql = db.validate_sql(sql)
            last_err = None
            break
        except Exception as e:
            last_err = str(e)
            res.steps.append(f"SQL falló (intento {attempt + 1}): {last_err}")
            if attempt < max_fix_attempts:
                fix_prompt = (
                    f"Pregunta: {question}\nSQL con error:\n{sql}\nError: {last_err}\n"
                    "Devuelve solo el SQL corregido."
                )
                try:
                    sql = _clean_sql(generate(system, fix_prompt))
                except Exception as e2:
                    last_err = f"No pude contactar a la IA: {e2}"
                    break

    if last_err:
        res.sql = sql
        res.error = (
            "No logré armar una consulta válida para esa pregunta. "
            "Intenta reformularla de forma más simple."
        )
        return res

    try:
        prompt = (
            f"Pregunta del usuario: {question}\n\n"
            f"Resultado de la consulta (CSV):\n{_df_to_text(res.data)}"
        )
        res.answer = generate(ANSWER_SYSTEM, prompt)
    except Exception as e:
        res.answer = "(La IA no pudo redactar la respuesta, pero aquí están los datos.)"
        res.error = str(e)
    return res


# ---------------------------------------------------------------------------
# Botón: diagnóstico + recomendaciones (con respaldo para la demo)
# ---------------------------------------------------------------------------
def recommend(id_usuario, con, generate: GenerateFn, provider: str = "ia") -> Result:
    res = Result(question=f"Recomendaciones para el usuario {id_usuario}")
    hist = db.get_user_history(con, id_usuario)
    res.data = hist
    if hist.empty:
        res.answer = "No hay datos para ese usuario."
        return res

    ind = indicadores(hist)
    prompt = "Indicadores del usuario:\n" + json.dumps(ind, ensure_ascii=False, indent=2)
    archivo = CACHE_DIR / f"reco_{id_usuario}_{provider}.txt"
    try:
        res.answer = generate(RECO_SYSTEM, prompt)
        res.source = "en vivo"
        try:
            CACHE_DIR.mkdir(exist_ok=True)
            archivo.write_text(res.answer, encoding="utf-8")
        except OSError:
            pass  # el respaldo es opcional, no debe romper la respuesta
    except Exception as e:
        if archivo.exists():
            res.answer = archivo.read_text(encoding="utf-8")
            res.source = f"respaldo guardado (falló la IA: {type(e).__name__})"
        else:
            res.error = f"No pude contactar a la IA y no hay respaldo guardado: {e}"
    return res
