"""Pruebas del motor Monte Carlo.  Ejecutar desde la raíz del proyecto:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from sim import montecarlo as mc

# Perfil sin variabilidad: el resultado es exacto y se puede verificar a mano.
DETERMINISTA = mc.Perfil(ing_media=10_000, ing_std=0, egr_media=7_000, egr_std=0, correlacion=0, n_meses=6)


def _hist(ingresos, egresos):
    return pd.DataFrame({"total_ingresos": ingresos, "total_egresos": egresos})


# ---------- perfil ----------
def test_perfil_requiere_minimo_de_meses_con_ingreso():
    assert mc.construir_perfil(_hist([100, 100, 0, 0], [50, 50, 50, 50])) is None


def test_perfil_ingreso_ignora_meses_en_cero_pero_egreso_usa_todos():
    p = mc.construir_perfil(_hist([1000, 2000, 3000, 0], [500, 500, 500, 900]))
    assert p.ing_media == pytest.approx(2000)
    assert p.egr_media == pytest.approx(600)
    assert p.n_meses == 3


def test_perfil_tiene_piso_de_variabilidad_y_correlacion_acotada():
    p = mc.construir_perfil(_hist([1000, 1000, 1000], [400, 400, 400]))
    assert p.ing_std == pytest.approx(50)       # 5% de la media
    assert -0.3 <= p.correlacion <= 0.9


# ---------- crédito ----------
def test_cuota_credito_valor_conocido():
    assert mc.cuota_credito(100_000, 0.12, 12) == pytest.approx(8884.88, abs=0.01)


def test_cuota_credito_sin_interes_y_plazo_invalido():
    assert mc.cuota_credito(12_000, 0.0, 12) == pytest.approx(1_000)
    with pytest.raises(ValueError):
        mc.cuota_credito(1_000, 0.1, 0)


# ---------- simulación ----------
def test_forma_y_reproducibilidad():
    a = mc.simular(DETERMINISTA, mc.Escenario(), horizonte=24, n_sim=300, semilla=7)
    b = mc.simular(DETERMINISTA, mc.Escenario(), horizonte=24, n_sim=300, semilla=7)
    assert a.saldo.shape == (300, 24)
    assert np.array_equal(a.saldo, b.saldo)


def test_saldo_determinista_es_flujo_por_meses():
    r = mc.simular(DETERMINISTA, mc.Escenario(saldo_inicial=500), horizonte=12, n_sim=10)
    assert r.saldo[:, -1] == pytest.approx(500 + 12 * 3_000)


def test_credito_resta_cuota_por_meses_vigentes():
    esc = mc.Escenario(cuota_credito=1_000, mes_inicio_credito=3, plazo_credito=4)
    r = mc.simular(DETERMINISTA, esc, horizonte=12, n_sim=10)
    assert r.saldo[:, -1] == pytest.approx(12 * 3_000 - 4 * 1_000)   # meses 3, 4, 5 y 6


def test_desempleo_pone_ingreso_en_cero_solo_en_la_ventana():
    esc = mc.Escenario(mes_inicio_ingreso=2, meses_sin_ingreso=3)
    r = mc.simular(DETERMINISTA, esc, horizonte=8, n_sim=10)
    assert (r.ingresos[:, 1:4] == 0).all()       # meses 2, 3 y 4
    assert (r.ingresos[:, [0, 4, 5, 6, 7]] > 0).all()


def test_factor_de_ingreso_y_gasto_extra():
    esc = mc.Escenario(factor_ingreso=0.8, gasto_extra_pct=0.1, gasto_extra_fijo=100)
    r = mc.simular(DETERMINISTA, esc, horizonte=6, n_sim=5)
    assert r.flujo[:, 0] == pytest.approx(8_000 - (7_000 * 1.1 + 100))


def test_mas_variabilidad_aumenta_el_riesgo():
    perfil = mc.Perfil(10_000, 1_000, 8_500, 200, 0.0, 6)
    tranquilo = mc.simular(perfil, mc.Escenario(volatilidad=1), 24, 3000).metricas()
    estres = mc.simular(perfil, mc.Escenario(volatilidad=3), 24, 3000).metricas()
    assert estres.prob_saldo_negativo > tranquilo.prob_saldo_negativo


def test_misma_semilla_hace_comparable_base_y_escenario():
    perfil = mc.Perfil(10_000, 1_000, 8_000, 500, 0.3, 6)
    base = mc.simular(perfil, mc.Escenario(), 12, 500)
    igual = mc.simular(perfil, mc.Escenario(cuota_credito=0.0), 12, 500)
    assert np.array_equal(base.saldo, igual.saldo)


def test_validaciones_de_entrada():
    with pytest.raises(ValueError):
        mc.simular(DETERMINISTA, mc.Escenario(), horizonte=0)


# ---------- métricas ----------
def test_bandas_ordenadas():
    perfil = mc.Perfil(10_000, 1_500, 8_000, 800, 0.2, 6)
    b = mc.simular(perfil, mc.Escenario(), 12, 1000).bandas()
    assert (b[10] <= b[25]).all() and (b[25] <= b[50]).all() and (b[50] <= b[75]).all() and (b[75] <= b[90]).all()


def test_meta_se_alcanza_en_el_mes_esperado():
    perfil = mc.Perfil(10_000, 0, 9_000, 0, 0, 6)   # ahorra 1,000 al mes
    m = mc.simular(perfil, mc.Escenario(meta_ahorro=5_000), 12, 50).metricas()
    assert m.prob_meta == 1.0
    assert m.mes_meta_mediano == 5


def test_meta_inalcanzable_y_sin_meta():
    perfil = mc.Perfil(10_000, 0, 9_000, 0, 0, 6)
    inalcanzable = mc.simular(perfil, mc.Escenario(meta_ahorro=1_000_000), 12, 50).metricas()
    assert inalcanzable.prob_meta == 0.0 and inalcanzable.mes_meta_mediano is None
    sin_meta = mc.simular(perfil, mc.Escenario(), 12, 50).metricas()
    assert sin_meta.prob_meta is None


def test_prob_saldo_negativo_extremos():
    seguro = mc.simular(DETERMINISTA, mc.Escenario(), 12, 50).metricas()
    assert seguro.prob_saldo_negativo == 0.0
    en_rojo = mc.simular(DETERMINISTA, mc.Escenario(gasto_extra_fijo=9_000), 12, 50).metricas()
    assert en_rojo.prob_saldo_negativo == 1.0


def test_resumen_texto_incluye_cifras_clave():
    esc = mc.Escenario(cuota_credito=2_000, meta_ahorro=20_000)
    base = mc.simular(DETERMINISTA, mc.Escenario(meta_ahorro=20_000), 12, 50).metricas()
    res = mc.simular(DETERMINISTA, esc, 12, 50).metricas()
    txt = mc.resumen_texto(DETERMINISTA, base, res, esc, 12)
    assert "$2,000" in txt and "20,000" in txt and "números rojos" in txt