"""Proveedor de IA: Google Gemini (gratis vía Google AI Studio).

Interfaz común para todos los proveedores:
    generate(system: str, prompt: str) -> str

Cuando hagamos la versión de Claude, solo se crea `llm_claude.py` con la
misma función `generate` y se cambia un import en app.py.
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

NAME = "Gemini"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def _client() -> genai.Client:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "Falta GOOGLE_API_KEY. Crea el archivo .env (copia .env.example) "
            "y pega tu llave de Google AI Studio."
        )
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=30_000),  # 30 s, en milisegundos
    )

def generate(system: str, prompt: str, temperature: float = 0.1, retries: int = 2) -> str:
    client = _client()
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
    )
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.models.generate_content(
                model=MODEL, contents=prompt, config=config
            )
            text = (resp.text or "").strip()
            if text:
                return text
            raise RuntimeError("Gemini regresó una respuesta vacía.")
        except Exception as e:  # reintento simple (límites gratuitos, red)
            last_error = e
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini falló después de {retries + 1} intentos: {last_error}")
