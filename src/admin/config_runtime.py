"""Configuración editable en runtime (persistida en SQLite).

`config.toml` se lee con `@lru_cache` al arrancar, así que no refleja cambios en
caliente. Este módulo guarda en SQLite los pocos ajustes que el administrador
puede cambiar sin reiniciar el servicio. Hoy: el encendido/apagado de JEV.

`None` significa "sin override": se usa el valor de `config.toml`.
"""
from __future__ import annotations

from . import basedatos

CLAVE_JEV = "jev_habilitado"


def _leer(clave: str) -> str | None:
    try:
        basedatos.init_db()
        with basedatos.conexion() as con:
            fila = con.execute("SELECT valor FROM config_runtime WHERE clave = ?", (clave,)).fetchone()
        return fila["valor"] if fila else None
    except Exception:
        # Sin base de datos (p. ej. CLI recién clonado): se usa config.toml.
        return None


def _escribir(clave: str, valor: str) -> None:
    basedatos.init_db()
    with basedatos.conexion() as con:
        con.execute(
            "INSERT INTO config_runtime (clave, valor) VALUES (?, ?) "
            "ON CONFLICT(clave) DO UPDATE SET valor = excluded.valor",
            (clave, valor),
        )


def jev_activo() -> bool | None:
    """Override del toggle de JEV: True/False, o None si no hay override."""
    valor = _leer(CLAVE_JEV)
    if valor is None:
        return None
    return valor.strip().lower() in ("1", "true", "si", "sí", "on")


def fijar_jev(activo: bool) -> None:
    """Persiste el toggle de JEV."""
    _escribir(CLAVE_JEV, "true" if activo else "false")


def config_actual() -> dict:
    """Configuración visible en el panel."""
    return {"jev_habilitado": jev_activo()}
