"""Genera datos Gold de DEMO (para probar la app sin correr todo el pipeline).

Mismo esquema que tu Gold real:
    id_usuario, mes, total_ingresos, total_egresos, capacidad_ahorro, ratio_endeudamiento

Cuando tengas tu Parquet real, bórralo de data/gold y copia el tuyo.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "data" / "gold" / "t_mx_master_financial_health" / "fecha_ejecucion=demo"
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
meses = pd.period_range("2025-01", periods=12, freq="M").astype(str)

rows = []
for u in range(1, 31):
    perfil = rng.choice(["ahorrador", "equilibrado", "apretado"], p=[0.3, 0.4, 0.3])
    base = {"ahorrador": 28000, "equilibrado": 18000, "apretado": 12000}[perfil]
    gasto_pct = {"ahorrador": 0.60, "equilibrado": 0.85, "apretado": 1.05}[perfil]
    deuda_base = {"ahorrador": 0.10, "equilibrado": 0.30, "apretado": 0.70}[perfil]
    for m in meses:
        p_sin = 0.75 if u > 27 else 0.05   # los últimos 3 usuarios quedan incompletos
        if rng.random() < p_sin:
            ingresos = 0.0
        else:
            ingresos = round(base * rng.uniform(0.85, 1.15), 2)
        egresos = round(base * gasto_pct * rng.uniform(0.80, 1.20), 2)
        ratio = round(deuda_base * 100 * rng.uniform(0.7, 1.3), 2)
        rows.append(
            dict(
                id_usuario=f"USR{u:04d}",
                mes=m,
                total_ingresos=ingresos,
                total_egresos=egresos,
                capacidad_ahorro=round(ingresos - egresos, 2),
                ratio_endeudamiento=ratio,
            )
        )

df = pd.DataFrame(rows)
df.to_parquet(OUT / "part-00000.parquet", index=False)
print(f"Listo: {len(df)} filas en {OUT}")
