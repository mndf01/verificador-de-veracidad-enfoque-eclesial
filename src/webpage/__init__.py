"""Interfaz web del verificador (FastAPI + HTMX + Tailwind).

Versión web del modo chat de `src/cli/chat.py`: misma sesión (`SesionChat`),
mismo orquestador, presentación en el navegador.

    verificador web                       # http://127.0.0.1:8000
    python -m src.webpage --port 8080
"""
from .app import crear_app

__all__ = ["crear_app"]
