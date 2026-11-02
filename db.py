"""Acceso a la capa Gold con DuckDB.

Lee SOLO la ejecución más reciente de Gold (una carpeta fecha_ejecucion=...)
para no duplicar meses si corriste el pipeline en varios días. Si existe una
ejecución real, ignora la carpeta de datos demo.
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
GOLD_DIR = BASE_DIR / "data" / "gold"
TABLE_NAME = "t_mx_master_financial_health"
DEMO_PARTITION = "fecha_ejecucion=demo"

# ---------------------------------------------------------------------------
# Validación de SQL (solo lectura)
# ---------------------------------------------------------------------------
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|export|"
    r"import|pragma|install|load|call|set|glob|getenv|current_setting|sniff_csv)\b"
    r"|\bread_\w+|\b\w+_scan\b|\bduckdb_\w+|\bpragma_\w+",
    re.IGNORECASE,
)
# FROM 'ruta/archivo.csv'  o  FROM "archivo.parquet": DuckDB lo trata como lectura de archivo.
_FILE_AS_TABLE = re.compile(r"\b(from|join)\s*'|\b(from|join)\s*\"[^\"]*[./\\][^\"]*\"", re.IGNORECASE)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", sql).strip()


def _strip_literals(sql: str) -> str:
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"(?:[^"]|"")*"', '""', sql)


def validate_sql(sql: str) -> str:
    """Limpia y valida que el SQL sea una sola consulta de solo lectura."""
    sql = _strip_comments(sql).rstrip(";").strip()
    if not re.match(r"^(select|with)\b", sql, re.IGNORECASE):
        raise ValueError("Solo se permiten consultas SELECT.")
    if _FILE_AS_TABLE.search(sql):
        raise ValueError("No se permite leer archivos desde la consulta.")
    plano = _strip_literals(sql)  # ignora texto entre comillas (alias, valores)
    if ";" in plano:
        raise ValueError("Solo se permite una consulta a la vez.")
    if _FORBIDDEN.search(plano):
        raise ValueError("La consulta contiene instrucciones no permitidas.")
    return sql


# ---------------------------------------------------------------------------
# Conexión
# ---------------------------------------------------------------------------
def find_parquet_files() -> list[str]:
    """Parquet de la ejecución más reciente (prefiere reales sobre demo)."""
    raiz = GOLD_DIR / TABLE_NAME
    if raiz.exists():
        particiones = [d for d in raiz.glob("fecha_ejecucion=*") if any(d.glob("*.parquet"))]
        reales = [d for d in particiones if d.name != DEMO_PARTITION]
        if reales or particiones:
            elegida = max(reales, key=lambda d: d.name) if reales else particiones[0]
            return sorted(str(p) for p in elegida.glob("*.parquet"))
    # Estructura distinta a la esperada: cualquier parquet dentro de data/gold
    return sorted(str(p) for p in GOLD_DIR.rglob("*.parquet"))


def source_label() -> str:
    """Nombre de la ejecución que se está usando (para mostrar en la app)."""
    files = find_parquet_files()
    return Path(files[0]).parent.name if files else "(sin datos)"


def get_connection() -> duckdb.DuckDBPyConnection:
    files = find_parquet_files()
    if not files:
        raise FileNotFoundError(
            f"No encontré archivos .parquet en {GOLD_DIR}. "
            "Corre `python Medallionv3.py` (o copia ahí tu salida Gold) "
            "o genera datos de prueba con `python make_demo_data.py`."
        )
    con = duckdb.connect(database=":memory:")
    file_list = ", ".join("'" + Path(f).as_posix().replace("'", "''") + "'" for f in files)
    # Se copia a una tabla en memoria: así ya no hace falta leer archivos después.
    con.execute(
        f"CREATE TABLE {TABLE_NAME} AS "
        f"SELECT * FROM read_parquet([{file_list}], union_by_name=true)"
    )
    try:  # defensa extra: bloquea lectura de archivos desde consultas generadas por la IA
        con.execute("SET enable_external_access=false")
    except Exception:
        pass
    return con


def run_query(con: duckdb.DuckDBPyConnection, sql: str, max_rows: int = 500) -> pd.DataFrame:
    sql = validate_sql(sql)
    return con.execute(f"SELECT * FROM ({sql}\n) LIMIT {max_rows}").df()


def get_schema_text(con: duckdb.DuckDBPyConnection) -> str:
    cols = con.execute(f"DESCRIBE {TABLE_NAME}").fetchall()
    return "\n".join(f"- {c[0]} ({c[1]})" for c in cols)


def get_user_ids(con: duckdb.DuckDBPyConnection) -> list:
    rows = con.execute(f"SELECT DISTINCT id_usuario FROM {TABLE_NAME} ORDER BY 1").fetchall()
    return [r[0] for r in rows]


def get_user_history(con: duckdb.DuckDBPyConnection, id_usuario) -> pd.DataFrame:
    return con.execute(
        f"SELECT * FROM {TABLE_NAME} WHERE id_usuario = ? ORDER BY mes",
        [id_usuario],
    ).df()
