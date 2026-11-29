"""Reglas de calidad y frescura sobre la capa Gold.

Las reglas trabajan sobre un DataFrame (la tabla Gold es chica), así se pueden
probar sin DuckDB y no dependen de un dialecto SQL.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

OK, WARN, ERROR = "ok", "warn", "error"
ICONO = {OK: "🟢", WARN: "🟡", ERROR: "🔴"}


@dataclass(frozen=True)
class Regla:
    nombre: str
    estado: str      # ok | warn | error
    valor: str
    detalle: str


def reglas_gold(df: pd.DataFrame) -> list[Regla]:
    """Chequeos de calidad sobre la tabla Gold completa."""
    total = len(df)
    reglas = [Regla("Filas en Gold", OK if total else ERROR, f"{total:,}", "La tabla no debe estar vacía.")]
    if total == 0:
        return reglas
    cols = set(df.columns)

    if {"id_usuario", "mes"} <= cols:
        dup = int(df.duplicated(subset=["id_usuario", "mes"]).sum())
        reglas.append(Regla("Duplicados usuario-mes", OK if dup == 0 else ERROR, f"{dup:,}",
                            "Cada usuario debe tener una sola fila por mes."))

    claves = [c for c in ("id_usuario", "mes") if c in cols]
    if claves:
        nulos = int(df[claves].isna().any(axis=1).sum())
        reglas.append(Regla("Llaves nulas", OK if nulos == 0 else ERROR, f"{nulos:,}",
                            "id_usuario y mes nunca deben venir vacíos."))

    montos = [c for c in ("total_ingresos", "total_egresos") if c in cols]
    if montos:
        neg = int((df[montos] < 0).any(axis=1).sum())
        reglas.append(Regla("Montos negativos", OK if neg == 0 else ERROR, f"{neg:,}",
                            "Ingresos y egresos se guardan como cantidades positivas."))

    if "total_ingresos" in cols:
        n0 = int((df["total_ingresos"] == 0).sum())
        reglas.append(Regla("Meses sin ingreso", OK if n0 == 0 else WARN, f"{n0:,} ({n0 / total:.0%})",
                            "Datos incompletos: la app los excluye de la tasa de ahorro y del ratio."))

    if "ratio_endeudamiento" in cols:
        r = df["ratio_endeudamiento"].replace([float("inf"), float("-inf")], pd.NA).dropna().astype(float)
        if len(r):
            # ¿Viene como fracción (0.35) o como porcentaje (35)? Se deduce de la mediana.
            umbral = 300.0 if r.median() > 5 else 3.0   # 300%
            n = int((df["ratio_endeudamiento"] > umbral).sum())
            reglas.append(Regla("Endeudamiento > 300%", OK if n == 0 else WARN, f"{n:,}",
                                "Casos extremos: conviene revisarlos antes de recomendar."))
    return reglas


def estado_general(reglas: list[Regla]) -> str:
    estados = {r.estado for r in reglas}
    return ERROR if ERROR in estados else WARN if WARN in estados else OK


def resumen_estado(reglas: list[Regla]) -> str:
    """Texto corto para la tarjeta: 'Sin hallazgos', '2 avisos' o '1 error'."""
    errores = sum(r.estado == ERROR for r in reglas)
    avisos = sum(r.estado == WARN for r in reglas)
    if errores:
        return f"{errores} error{'es' if errores > 1 else ''}"
    if avisos:
        return f"{avisos} aviso{'s' if avisos > 1 else ''}"
    return "Sin hallazgos"


# ---------------------------------------------------------------------------
# Frescura y manifest
# ---------------------------------------------------------------------------
def edad_dias(archivos: list[str]) -> float | None:
    """Días desde la última modificación de los parquet (None si no hay)."""
    mtimes = [Path(a).stat().st_mtime for a in archivos if Path(a).exists()]
    return (time.time() - max(mtimes)) / 86400 if mtimes else None


def estado_frescura(dias: float | None, verde: float = 7, amarillo: float = 30) -> str:
    """SLA de frescura: verde hasta 7 días, amarillo hasta 30, rojo después."""
    if dias is None:
        return ERROR
    return OK if dias <= verde else WARN if dias <= amarillo else ERROR


def texto_edad(dias: float | None) -> str:
    if dias is None:
        return "sin datos"
    if dias < 1:
        return "hoy"
    return f"hace {dias:.0f} d"


def ultimo_manifest(gold_dir, tabla: str, demo: str = "fecha_ejecucion=demo") -> dict | None:
    """Lee el _manifest.json de la ejecución más reciente (prefiere reales sobre demo)."""
    raiz = Path(gold_dir) / tabla
    if not raiz.exists():
        return None
    candidatos = list(raiz.glob("fecha_ejecucion=*/_manifest.json"))
    if not candidatos:
        return None
    reales = [p for p in candidatos if p.parent.name != demo]
    elegido = max(reales, key=lambda p: p.parent.name) if reales else candidatos[0]
    try:
        return json.loads(elegido.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None