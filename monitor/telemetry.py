"""Telemetría ligera del Digital Twin.

Cada llamada a la IA y cada corrida del pipeline deja UNA línea JSON en logs/.
Sin servidores ni orquestador: es monitoreo basado en logs locales.

    logs/ia_calls.jsonl       <- lo escribe ai/llm_claude.py en cada llamada
    logs/pipeline_runs.jsonl  <- lo escribe tu pipeline al terminar (ver registrar_corrida_pipeline)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
IA_LOG = "ia_calls.jsonl"
PIPELINE_LOG = "pipeline_runs.jsonl"


def registrar(nombre_log: str, evento: dict, log_dir: Path | str | None = None) -> None:
    """Agrega una línea al log. NUNCA lanza: el monitoreo no debe romper la app."""
    try:
        ruta = Path(log_dir or LOG_DIR) / nombre_log
        ruta.parent.mkdir(parents=True, exist_ok=True)
        evento = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **evento}
        with ruta.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evento, ensure_ascii=False, default=str) + "\n")
    except Exception:  # noqa: BLE001
        pass


def leer(nombre_log: str, log_dir: Path | str | None = None, ultimos: int = 1000) -> list[dict]:
    """Últimas `ultimos` líneas del log. Ignora líneas dañadas."""
    ruta = Path(log_dir or LOG_DIR) / nombre_log
    if not ruta.exists():
        return []
    filas: list[dict] = []
    try:
        lineas = ruta.read_text(encoding="utf-8").splitlines()[-ultimos:]
    except OSError:
        return []
    for linea in lineas:
        try:
            filas.append(json.loads(linea))
        except json.JSONDecodeError:
            continue
    return filas


# ---------------------------------------------------------------------------
# IA
# ---------------------------------------------------------------------------
def registrar_llamada_ia(modelo, latencia_ms, ok, error=None, tokens_in=None, tokens_out=None,
                         intentos=1, log_dir=None) -> None:
    registrar(IA_LOG, {
        "modelo": modelo, "latencia_ms": latencia_ms, "ok": bool(ok), "error": error,
        "tokens_in": tokens_in, "tokens_out": tokens_out, "intentos": intentos,
    }, log_dir)


def resumen_ia(filas: list[dict]) -> dict:
    """Métricas agregadas de las llamadas a la IA."""
    n = len(filas)
    if n == 0:
        return {"n": 0}
    oks = [f for f in filas if f.get("ok")]
    lat = [f["latencia_ms"] for f in oks if isinstance(f.get("latencia_ms"), (int, float))]
    return {
        "n": n,
        "ok": len(oks),
        "ok_pct": len(oks) / n,
        "p50": float(np.percentile(lat, 50)) if lat else None,
        "p95": float(np.percentile(lat, 95)) if lat else None,
        "tokens_in": sum(f.get("tokens_in") or 0 for f in filas),
        "tokens_out": sum(f.get("tokens_out") or 0 for f in filas),
        "errores": [f for f in filas if not f.get("ok")][-5:],
    }


def costo_estimado_usd(resumen: dict) -> float | None:
    """Costo aproximado, SOLO si defines los precios de tu modelo en el .env:

        PRECIO_ENTRADA_USD_POR_MTOK=...
        PRECIO_SALIDA_USD_POR_MTOK=...

    (míralos en console.anthropic.com; no los asumo para no darte un número inventado).
    """
    try:
        p_in = float(os.getenv("PRECIO_ENTRADA_USD_POR_MTOK", ""))
        p_out = float(os.getenv("PRECIO_SALIDA_USD_POR_MTOK", ""))
    except ValueError:
        return None
    if not resumen.get("n"):
        return 0.0
    return resumen["tokens_in"] / 1e6 * p_in + resumen["tokens_out"] / 1e6 * p_out


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def registrar_corrida_pipeline(bronze, silver, gold, advertencias=0, errores_criticos=0,
                               duracion_s=None, log_dir=None) -> None:
    """Llámala al final de tu pipeline para que el tablero muestre el embudo por capa.

        from monitor.telemetry import registrar_corrida_pipeline
        registrar_corrida_pipeline(bronze=800, silver=760, gold=336, advertencias=2)
    """
    registrar(PIPELINE_LOG, {
        "bronze": bronze, "silver": silver, "gold": gold,
        "advertencias": advertencias, "errores_criticos": errores_criticos, "duracion_s": duracion_s,
    }, log_dir)