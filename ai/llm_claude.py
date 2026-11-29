"""Proveedor de IA: Anthropic Claude.

Misma interfaz que llm_gemini.py:
    NAME, MODEL, generate(system, prompt) -> str

Endurecido:
- Errores que reintentar no arregla (llave inválida, petición mal formada, modelo
  inexistente) fallan al instante y con un mensaje claro, sin esperar reintentos.
- El SDK no reintenta por su cuenta (max_retries=0): el único bucle de reintentos
  es el de abajo (antes eran hasta 9 intentos: 3 del SDK por cada uno nuestro).
- Cada llamada deja una línea en logs/ia_calls.jsonl para la pestaña de monitoreo.
"""
from __future__ import annotations

import os
import time

from anthropic import (
    Anthropic,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
)
from dotenv import load_dotenv

try:  # el monitoreo es opcional: si falta, la IA sigue funcionando igual
    from monitor.telemetry import registrar_llamada_ia
except Exception:  # noqa: BLE001
    def registrar_llamada_ia(*args, **kwargs):
        return None

load_dotenv()

NAME = "Claude"
MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

# Errores que volver a intentar no arregla.
_NO_REINTENTAR = (AuthenticationError, PermissionDeniedError, BadRequestError, NotFoundError)


def _client() -> Anthropic:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "Falta ANTHROPIC_API_KEY. Agrégala a tu archivo .env "
            "(la creas en console.anthropic.com)."
        )
    return Anthropic(api_key=key, timeout=30.0, max_retries=0)


def _explicar(e: Exception) -> str:
    """Mensaje claro para errores que no tiene caso reintentar."""
    if isinstance(e, AuthenticationError):
        return "La API key de Anthropic no es válida o fue revocada (revisa ANTHROPIC_API_KEY en tu .env)."
    if isinstance(e, PermissionDeniedError):
        return "Tu API key no tiene permiso para usar este modelo o recurso."
    if isinstance(e, NotFoundError):
        return f"El modelo '{MODEL}' no existe o no está disponible para tu cuenta (revisa CLAUDE_MODEL)."
    if isinstance(e, BadRequestError):
        return f"Anthropic rechazó la petición (revisa saldo, modelo y tamaño del prompt): {e}"
    return str(e)


def generate(system: str, prompt: str, temperature: float = 0.1, retries: int = 2) -> str:
    inicio = time.perf_counter()

    def ms() -> int:
        return round((time.perf_counter() - inicio) * 1000)

    try:
        client = _client()
    except Exception as e:  # noqa: BLE001
        registrar_llamada_ia(MODEL, ms(), False, error=str(e), intentos=0)
        raise

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=1500,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            if text:
                uso = getattr(resp, "usage", None)
                registrar_llamada_ia(
                    MODEL, ms(), True,
                    tokens_in=getattr(uso, "input_tokens", None),
                    tokens_out=getattr(uso, "output_tokens", None),
                    intentos=attempt + 1,
                )
                return text
            raise RuntimeError("Claude regresó una respuesta vacía.")
        except Exception as e:  # noqa: BLE001
            last_error = e
            if isinstance(e, _NO_REINTENTAR):  # no tiene caso insistir
                mensaje = _explicar(e)
                registrar_llamada_ia(MODEL, ms(), False, error=mensaje, intentos=attempt + 1)
                raise RuntimeError(mensaje) from e
            if attempt < retries:  # red o saturación: espera y reintenta
                time.sleep(2 * (attempt + 1))
    registrar_llamada_ia(MODEL, ms(), False, error=str(last_error), intentos=retries + 1)
    raise RuntimeError(f"Claude falló después de {retries + 1} intentos: {last_error}")