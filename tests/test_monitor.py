"""Pruebas de monitor/telemetry.py y monitor/checks.py."""
import json
import os
import time

import pandas as pd
import pytest

from monitor import checks, telemetry


# ---------- telemetría ----------
def test_registrar_y_leer(tmp_path):
    telemetry.registrar_llamada_ia("m", 1200, True, tokens_in=10, tokens_out=5, log_dir=tmp_path)
    telemetry.registrar_llamada_ia("m", 300, False, error="503", log_dir=tmp_path)
    filas = telemetry.leer(telemetry.IA_LOG, tmp_path)
    assert len(filas) == 2
    assert filas[0]["ok"] is True and filas[1]["error"] == "503"
    assert "ts" in filas[0]


def test_leer_sin_archivo_y_con_lineas_danadas(tmp_path):
    assert telemetry.leer("no_existe.jsonl", tmp_path) == []
    (tmp_path / "x.jsonl").write_text('{"a": 1}\nbasura{{\n{"a": 2}\n', encoding="utf-8")
    assert [f["a"] for f in telemetry.leer("x.jsonl", tmp_path)] == [1, 2]


def test_registrar_nunca_lanza(tmp_path):
    archivo = tmp_path / "es_un_archivo"
    archivo.write_text("x")
    telemetry.registrar("log.jsonl", {"a": 1}, log_dir=archivo)   # el "directorio" es un archivo: debe fallar en silencio


def test_resumen_ia():
    filas = [
        {"ok": True, "latencia_ms": 1000, "tokens_in": 100, "tokens_out": 50},
        {"ok": True, "latencia_ms": 3000, "tokens_in": 200, "tokens_out": 70},
        {"ok": False, "latencia_ms": 500, "error": "503", "tokens_in": None, "tokens_out": None},
    ]
    r = telemetry.resumen_ia(filas)
    assert r["n"] == 3 and r["ok"] == 2
    assert r["ok_pct"] == pytest.approx(2 / 3)
    assert r["p50"] == pytest.approx(2000)
    assert r["tokens_in"] == 300 and r["tokens_out"] == 120
    assert r["errores"][0]["error"] == "503"
    assert telemetry.resumen_ia([]) == {"n": 0}


def test_costo_solo_con_precios_configurados(monkeypatch):
    r = {"n": 2, "tokens_in": 1_000_000, "tokens_out": 500_000}
    monkeypatch.delenv("PRECIO_ENTRADA_USD_POR_MTOK", raising=False)
    monkeypatch.delenv("PRECIO_SALIDA_USD_POR_MTOK", raising=False)
    assert telemetry.costo_estimado_usd(r) is None            # sin precios no se inventa un costo
    monkeypatch.setenv("PRECIO_ENTRADA_USD_POR_MTOK", "1")
    monkeypatch.setenv("PRECIO_SALIDA_USD_POR_MTOK", "4")
    assert telemetry.costo_estimado_usd(r) == pytest.approx(1 + 2)


def test_registrar_corrida_pipeline(tmp_path):
    telemetry.registrar_corrida_pipeline(800, 760, 336, advertencias=2, log_dir=tmp_path)
    u = telemetry.leer(telemetry.PIPELINE_LOG, tmp_path)[-1]
    assert (u["bronze"], u["silver"], u["gold"], u["advertencias"]) == (800, 760, 336, 2)


# ---------- reglas de calidad ----------
def _gold(**cambios):
    df = pd.DataFrame({
        "id_usuario": ["U1", "U1", "U2", "U2"],
        "mes": ["2026-01", "2026-02", "2026-01", "2026-02"],
        "total_ingresos": [1000.0, 1200.0, 900.0, 1100.0],
        "total_egresos": [800.0, 900.0, 700.0, 800.0],
        "ratio_endeudamiento": [0.8, 0.75, 0.78, 0.73],
    })
    for col, vals in cambios.items():
        df[col] = vals
    return df


def _por_nombre(reglas):
    return {r.nombre: r for r in reglas}


def test_gold_sano_no_tiene_hallazgos():
    reglas = checks.reglas_gold(_gold())
    assert checks.estado_general(reglas) == checks.OK
    assert checks.resumen_estado(reglas) == "Sin hallazgos"


def test_tabla_vacia_es_error():
    reglas = checks.reglas_gold(pd.DataFrame(columns=_gold().columns))
    assert checks.estado_general(reglas) == checks.ERROR


def test_duplicados_nulos_y_negativos_son_errores():
    df = _gold(id_usuario=["U1", "U1", "U1", None], mes=["2026-01", "2026-01", "2026-02", "2026-02"],
               total_egresos=[800.0, -5.0, 700.0, 800.0])
    r = _por_nombre(checks.reglas_gold(df))
    assert r["Duplicados usuario-mes"].estado == checks.ERROR
    assert r["Llaves nulas"].estado == checks.ERROR
    assert r["Montos negativos"].estado == checks.ERROR
    assert checks.resumen_estado(list(r.values())) == "3 errores"


def test_meses_sin_ingreso_es_aviso():
    r = _por_nombre(checks.reglas_gold(_gold(total_ingresos=[0.0, 1200.0, 0.0, 1100.0])))
    assert r["Meses sin ingreso"].estado == checks.WARN
    assert "2 (50%)" in r["Meses sin ingreso"].valor


@pytest.mark.parametrize("ratios, esperado", [
    ([0.8, 3.5, 0.7, 0.9], checks.WARN),        # como fracción: 3.5 = 350%
    ([0.8, 2.9, 0.7, 0.9], checks.OK),
    ([80.0, 350.0, 70.0, 90.0], checks.WARN),   # como porcentaje
    ([80.0, 250.0, 70.0, 90.0], checks.OK),
])
def test_endeudamiento_detecta_la_escala(ratios, esperado):
    r = _por_nombre(checks.reglas_gold(_gold(ratio_endeudamiento=ratios)))
    assert r["Endeudamiento > 300%"].estado == esperado


def test_columnas_faltantes_no_truenan():
    reglas = checks.reglas_gold(pd.DataFrame({"x": [1, 2, 3]}))
    assert [r.nombre for r in reglas] == ["Filas en Gold"]


# ---------- frescura y manifest ----------
def test_edad_y_estado_de_frescura(tmp_path):
    reciente, viejo = tmp_path / "a.parquet", tmp_path / "b.parquet"
    reciente.write_text("x")
    viejo.write_text("x")
    hace_40_dias = time.time() - 40 * 86400
    os.utime(viejo, (hace_40_dias, hace_40_dias))

    assert checks.edad_dias([str(reciente)]) < 1
    assert checks.edad_dias([str(viejo)]) == pytest.approx(40, abs=0.1)
    assert checks.edad_dias([str(viejo), str(reciente)]) < 1      # cuenta el más reciente
    assert checks.edad_dias([]) is None

    assert checks.estado_frescura(2) == checks.OK
    assert checks.estado_frescura(15) == checks.WARN
    assert checks.estado_frescura(40) == checks.ERROR
    assert checks.estado_frescura(None) == checks.ERROR
    assert checks.texto_edad(0.2) == "hoy" and checks.texto_edad(3.4) == "hace 3 d"


def test_ultimo_manifest_prefiere_real_sobre_demo(tmp_path):
    tabla = tmp_path / "t"
    for nombre, marca in (("fecha_ejecucion=demo", "demo"), ("fecha_ejecucion=2026-10-08", "vieja"),
                          ("fecha_ejecucion=2026-10-29", "nueva")):
        (tabla / nombre).mkdir(parents=True)
        (tabla / nombre / "_manifest.json").write_text(json.dumps({"marca": marca}))
    assert checks.ultimo_manifest(tmp_path, "t")["marca"] == "nueva"


def test_ultimo_manifest_casos_borde(tmp_path):
    assert checks.ultimo_manifest(tmp_path, "t") is None                      # no existe la tabla
    (tmp_path / "t" / "fecha_ejecucion=demo").mkdir(parents=True)
    assert checks.ultimo_manifest(tmp_path, "t") is None                      # sin manifest
    (tmp_path / "t" / "fecha_ejecucion=demo" / "_manifest.json").write_text("{roto")
    assert checks.ultimo_manifest(tmp_path, "t") is None                      # manifest dañado