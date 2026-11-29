"""Motor Monte Carlo del Digital Twin financiero.
 
Toma el historial mensual de un usuario (capa Gold), estima cómo se comporta
(media, variabilidad y correlación de ingresos y egresos) y genera miles de
trayectorias posibles de su saldo acumulado bajo un escenario.
 
No depende de Streamlit: se puede probar y reutilizar por separado.
"""
from __future__ import annotations
 
from dataclasses import dataclass
 
import numpy as np
import pandas as pd
 
MIN_MESES = 3                     # meses con ingreso necesarios para simular
HORIZONTES = (12, 24, 36)         # meses
PERCENTILES = (10, 25, 50, 75, 90)
_PISO_STD = 0.05                  # la variabilidad nunca baja de 5% de la media
 
 
def dinero(x: float) -> str:
    """$1,234 / -$1,234."""
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"
 
 
# ---------------------------------------------------------------------------
# Perfil del usuario
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Perfil:
    ing_media: float
    ing_std: float
    egr_media: float
    egr_std: float
    correlacion: float   # entre ingresos y egresos, acotada a [-0.3, 0.9]
    n_meses: int         # meses con ingreso registrado usados para el perfil
 
 
def construir_perfil(hist: pd.DataFrame) -> Perfil | None:
    """Estima el perfil desde el historial Gold de UN usuario.
 
    - Ingresos: solo meses con ingreso > 0 (un mes en 0 es dato incompleto,
      igual que en el resumen de la app).
    - Egresos: todos los meses (el gasto sí ocurrió aunque no se vea el ingreso).
    Regresa None si hay menos de MIN_MESES meses con ingreso.
    """
    hist = hist.dropna(subset=["total_ingresos", "total_egresos"])
    con_ing = hist[hist["total_ingresos"] > 0]
    if len(con_ing) < MIN_MESES:
        return None
 
    ing = con_ing["total_ingresos"].astype(float)
    egr_todos = hist["total_egresos"].astype(float)
    ing_media, egr_media = float(ing.mean()), float(egr_todos.mean())
    ing_std = max(float(ing.std(ddof=1)), _PISO_STD * ing_media)
    egr_std = max(float(egr_todos.std(ddof=1)), _PISO_STD * egr_media)
 
    egr_pareado = con_ing["total_egresos"].astype(float)
    if ing.std(ddof=1) > 0 and egr_pareado.std(ddof=1) > 0:   # con una serie constante no hay correlación
        corr = float(np.clip(ing.corr(egr_pareado), -0.3, 0.9))
    else:
        corr = 0.0
    return Perfil(ing_media, ing_std, egr_media, egr_std, corr, len(con_ing))
 
 
def cuota_credito(monto: float, tasa_anual: float, plazo_meses: int) -> float:
    """Pago mensual fijo de un crédito (sistema francés). tasa_anual en fracción: 0.18 = 18%."""
    if plazo_meses <= 0:
        raise ValueError("El plazo debe ser mayor a 0 meses.")
    r = tasa_anual / 12
    if r == 0:
        return monto / plazo_meses
    return monto * r / (1 - (1 + r) ** -plazo_meses)
 
 
# ---------------------------------------------------------------------------
# Escenario
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Escenario:
    nombre: str = "Situación actual"
    saldo_inicial: float = 0.0
    meta_ahorro: float | None = None
    # Crédito: cuota mensual desde mes_inicio_credito, durante plazo_credito meses (None = sin fin)
    cuota_credito: float = 0.0
    mes_inicio_credito: int = 1
    plazo_credito: int | None = None
    # Ingreso: desde mes_inicio_ingreso se multiplica por factor_ingreso;
    # los primeros meses_sin_ingreso de ese tramo el ingreso es 0 (desempleo)
    factor_ingreso: float = 1.0
    mes_inicio_ingreso: int = 1
    meses_sin_ingreso: int = 0
    # Gasto
    gasto_extra_pct: float = 0.0
    gasto_extra_fijo: float = 0.0
    # Estrés: multiplica la variabilidad histórica
    volatilidad: float = 1.0
 
    def describir(self) -> str:
        partes = []
        if self.cuota_credito > 0:
            fin = f" por {self.plazo_credito} meses" if self.plazo_credito else ""
            partes.append(
                f"crédito con cuota mensual de {dinero(self.cuota_credito)} "
                f"desde el mes {self.mes_inicio_credito}{fin}"
            )
        if self.meses_sin_ingreso > 0:
            partes.append(f"{self.meses_sin_ingreso} meses sin ingreso desde el mes {self.mes_inicio_ingreso}")
        if self.factor_ingreso != 1.0:
            partes.append(
                f"ingreso {(self.factor_ingreso - 1) * 100:+.0f}% desde el mes "
                f"{self.mes_inicio_ingreso + self.meses_sin_ingreso}"
            )
        if self.gasto_extra_pct:
            partes.append(f"gasto {self.gasto_extra_pct * 100:+.0f}%")
        if self.gasto_extra_fijo:
            partes.append(f"gasto fijo extra de {dinero(self.gasto_extra_fijo)} al mes")
        if self.volatilidad != 1.0:
            partes.append(f"variabilidad {self.volatilidad:.2g}x la histórica")
        return "; ".join(partes) if partes else "sin cambios respecto a su comportamiento histórico"
 
 
# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Metricas:
    prob_saldo_negativo: float        # P(el saldo cae bajo 0 en algún mes)
    prob_mes_deficit: float           # P(un mes cualquiera gasta más de lo que gana)
    flujo_medio: float                # ingreso - egreso mensual promedio
    saldo_final_p10: float
    saldo_final_p50: float
    saldo_final_p90: float
    peor_saldo_p10: float             # en el 10% de casos más adversos, el saldo llegó a caer a esto
    prob_meta: float | None = None    # P(alcanzar la meta dentro del horizonte)
    mes_meta_mediano: float | None = None
 
 
@dataclass(frozen=True)
class Resultado:
    escenario: Escenario
    horizonte: int
    n_sim: int
    ingresos: np.ndarray   # (n_sim, horizonte)
    egresos: np.ndarray
    saldo: np.ndarray      # saldo acumulado al cierre de cada mes
 
    @property
    def flujo(self) -> np.ndarray:
        return self.ingresos - self.egresos
 
    def bandas(self) -> dict[int, np.ndarray]:
        """Percentiles del saldo mes a mes."""
        return {p: np.percentile(self.saldo, p, axis=0) for p in PERCENTILES}
 
    def metricas(self) -> Metricas:
        saldo, meta = self.saldo, self.escenario.meta_ahorro
        final = saldo[:, -1]
        prob_meta = mes_meta = None
        if meta:
            alcanzo = saldo >= meta
            llego = alcanzo.any(axis=1)
            prob_meta = float(llego.mean())
            if llego.any():
                mes_meta = float(np.median(alcanzo[llego].argmax(axis=1) + 1))
        return Metricas(
            prob_saldo_negativo=float((saldo < 0).any(axis=1).mean()),
            prob_mes_deficit=float((self.flujo < 0).mean()),
            flujo_medio=float(self.flujo.mean()),
            saldo_final_p10=float(np.percentile(final, 10)),
            saldo_final_p50=float(np.percentile(final, 50)),
            saldo_final_p90=float(np.percentile(final, 90)),
            peor_saldo_p10=float(np.percentile(saldo.min(axis=1), 10)),
            prob_meta=prob_meta,
            mes_meta_mediano=mes_meta,
        )
 
 
# ---------------------------------------------------------------------------
# Simulación
# ---------------------------------------------------------------------------
def simular(
    perfil: Perfil,
    escenario: Escenario,
    horizonte: int = 12,
    n_sim: int = 2000,
    semilla: int = 42,
) -> Resultado:
    """Simula n_sim trayectorias de `horizonte` meses (vectorizado con numpy).
 
    Con la misma semilla, la situación actual y cualquier escenario usan los
    mismos números aleatorios: la diferencia entre ambos se debe al escenario,
    no al azar.
    """
    if horizonte < 1 or n_sim < 1:
        raise ValueError("horizonte y n_sim deben ser positivos.")
 
    rng = np.random.default_rng(semilla)
    z_ing = rng.standard_normal((n_sim, horizonte))
    z_otro = rng.standard_normal((n_sim, horizonte))
    rho = perfil.correlacion
    z_egr = rho * z_ing + np.sqrt(1 - rho**2) * z_otro   # egresos correlacionados con ingresos
 
    meses = np.arange(1, horizonte + 1)
    e = escenario
 
    # Ingreso: factor desde el cambio y ceros durante el desempleo
    factor = np.where(meses >= e.mes_inicio_ingreso, e.factor_ingreso, 1.0)
    en_desempleo = (meses >= e.mes_inicio_ingreso) & (meses < e.mes_inicio_ingreso + e.meses_sin_ingreso)
    ingresos = (perfil.ing_media + perfil.ing_std * e.volatilidad * z_ing) * factor
    ingresos = np.clip(ingresos, 0, None) * ~en_desempleo
 
    # Egreso: gasto variable (+ extra) y cuota del crédito mientras esté vigente
    cuota = np.zeros(horizonte)
    if e.cuota_credito > 0:
        fin = e.mes_inicio_credito + e.plazo_credito if e.plazo_credito else np.inf
        cuota = np.where((meses >= e.mes_inicio_credito) & (meses < fin), e.cuota_credito, 0.0)
    egresos = np.clip(perfil.egr_media + perfil.egr_std * e.volatilidad * z_egr, 0, None)
    egresos = egresos * (1 + e.gasto_extra_pct) + e.gasto_extra_fijo + cuota
 
    saldo = e.saldo_inicial + np.cumsum(ingresos - egresos, axis=1)
    return Resultado(e, horizonte, n_sim, ingresos, egresos, saldo)
 
 
# ---------------------------------------------------------------------------
# Texto para la IA
# ---------------------------------------------------------------------------
def resumen_texto(perfil: Perfil, base: Metricas, esc: Metricas, escenario: Escenario, horizonte: int) -> str:
    """Resumen con las cifras exactas que Claude debe explicar (no inventa nada)."""
    lineas = [
        f"Perfil histórico ({perfil.n_meses} meses con ingreso): ingreso promedio {dinero(perfil.ing_media)}, "
        f"gasto promedio {dinero(perfil.egr_media)}.",
        f"Escenario simulado a {horizonte} meses: {escenario.describir()}.",
        f"Ahorro acumulado inicial: {dinero(escenario.saldo_inicial)}.",
        "",
        "Situación actual -> Escenario:",
        f"- Probabilidad de quedar en números rojos: {base.prob_saldo_negativo:.0%} -> {esc.prob_saldo_negativo:.0%}",
        f"- Flujo mensual promedio: {dinero(base.flujo_medio)} -> {dinero(esc.flujo_medio)}",
        f"- Saldo final, caso típico (mediana): {dinero(base.saldo_final_p50)} -> {dinero(esc.saldo_final_p50)}",
        f"- Saldo final, caso adverso (percentil 10): {dinero(base.saldo_final_p10)} -> {dinero(esc.saldo_final_p10)}",
        f"- Saldo final, caso favorable (percentil 90): {dinero(base.saldo_final_p90)} -> {dinero(esc.saldo_final_p90)}",
    ]
    if escenario.meta_ahorro and esc.prob_meta is not None:
        mes = f" (en el mes {esc.mes_meta_mediano:.0f}, caso típico)" if esc.mes_meta_mediano else ""
        lineas.append(
            f"- Meta de ahorro de {dinero(escenario.meta_ahorro)}: probabilidad de alcanzarla "
            f"{base.prob_meta:.0%} -> {esc.prob_meta:.0%}{mes}"
        )
    return "\n".join(lineas)
 