"""Pruebas de ai/llm_claude.py: reintentos, errores fatales y registro de llamadas.

No llaman a la API: se reemplaza el cliente por uno falso.
"""
import pytest

pytest.importorskip("anthropic")
pytest.importorskip("dotenv")

from ai import llm_claude  # noqa: E402


class _Fatal(Exception):
    """Representa un error que no se arregla reintentando (p. ej. llave inválida)."""


class _Bloque:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Resp:
    def __init__(self, text="hola"):
        self.content = [_Bloque(text)]
        self.usage = type("U", (), {"input_tokens": 10, "output_tokens": 5})()


class _Cliente:
    def __init__(self, acciones):
        self.acciones = list(acciones)
        self.llamadas = 0
        self.messages = self

    def create(self, **kwargs):
        self.llamadas += 1
        accion = self.acciones.pop(0)
        if isinstance(accion, Exception):
            raise accion
        return accion


@pytest.fixture
def entorno(monkeypatch):
    registros = []
    monkeypatch.setattr(llm_claude.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm_claude, "registrar_llamada_ia", lambda *a, **k: registros.append((a, k)))
    monkeypatch.setattr(llm_claude, "_NO_REINTENTAR", (_Fatal,))

    def usar(acciones):
        cliente = _Cliente(acciones)
        monkeypatch.setattr(llm_claude, "_client", lambda: cliente)
        return cliente

    return usar, registros


def test_exito_al_primer_intento_registra_tokens(entorno):
    usar, registros = entorno
    cliente = usar([_Resp("hola")])
    assert llm_claude.generate("s", "p") == "hola"
    assert cliente.llamadas == 1
    (a, k), = registros
    assert a[2] is True and k["tokens_in"] == 10 and k["tokens_out"] == 5 and k["intentos"] == 1


def test_reintenta_errores_transitorios(entorno):
    usar, registros = entorno
    cliente = usar([Exception("503 saturado"), _Resp("listo")])
    assert llm_claude.generate("s", "p") == "listo"
    assert cliente.llamadas == 2
    assert registros[-1][1]["intentos"] == 2


def test_error_fatal_no_se_reintenta(entorno):
    usar, registros = entorno
    cliente = usar([_Fatal("401")])
    with pytest.raises(RuntimeError):
        llm_claude.generate("s", "p")
    assert cliente.llamadas == 1                       # sin reintentos
    assert registros[-1][0][2] is False                # se registró como fallida


def test_agota_los_reintentos(entorno):
    usar, registros = entorno
    cliente = usar([Exception("503")] * 3)
    with pytest.raises(RuntimeError, match="3 intentos"):
        llm_claude.generate("s", "p")
    assert cliente.llamadas == 3
    assert registros[-1][1]["intentos"] == 3


def test_respuesta_vacia_se_reintenta(entorno):
    usar, _ = entorno
    cliente = usar([_Resp("   "), _Resp("ahora sí")])
    assert llm_claude.generate("s", "p") == "ahora sí"
    assert cliente.llamadas == 2


def test_sin_api_key_falla_claro_y_se_registra(monkeypatch):
    registros = []
    monkeypatch.setattr(llm_claude, "registrar_llamada_ia", lambda *a, **k: registros.append(a))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm_claude.generate("s", "p")
    assert registros and registros[0][2] is False