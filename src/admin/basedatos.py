"""Persistencia del panel de administración en SQLite (stdlib, portable).

Un solo archivo (`data/admin/admin.db`) guarda: usuarios, sesiones, documentos
subidos y telemetría de uso. SQLite se elige por portabilidad: un archivo, sin
servidor de base de datos, fácil de mover entre servidores.

El esquema se crea de forma idempotente al primer uso (`init_db`).
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

_LOCK = threading.Lock()

ESQUEMA = """
CREATE TABLE IF NOT EXISTS usuarios (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    usuario     TEXT NOT NULL UNIQUE,
    hash        TEXT NOT NULL,
    salt        TEXT NOT NULL,
    creado_en   TEXT NOT NULL,
    activo      INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS sesiones (
    token       TEXT PRIMARY KEY,
    usuario_id  INTEGER NOT NULL,
    creado_en   TEXT NOT NULL,
    expira_en   TEXT NOT NULL,
    FOREIGN KEY (usuario_id) REFERENCES usuarios(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documentos (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre           TEXT NOT NULL,
    tipo             TEXT NOT NULL,          -- pdf | url | crawl
    origen           TEXT NOT NULL,          -- ruta guardada o URL
    nivel_autoridad  REAL NOT NULL,
    categoria        TEXT NOT NULL,
    fragmentos       INTEGER NOT NULL DEFAULT 0,
    estado           TEXT NOT NULL,          -- ok | error
    detalle          TEXT NOT NULL DEFAULT '',
    creado_por       TEXT NOT NULL DEFAULT '',
    creado_en        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetria (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    veredicto    TEXT,
    probabilidad REAL,
    fuente       TEXT NOT NULL DEFAULT '',   -- url | premisa
    jev_activo   INTEGER NOT NULL DEFAULT 0,
    duracion_ms  INTEGER NOT NULL DEFAULT 0,
    ok           INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS config_runtime (
    clave TEXT PRIMARY KEY,
    valor TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_telemetria_ts ON telemetria(ts);
CREATE INDEX IF NOT EXISTS idx_sesiones_expira ON sesiones(expira_en);
"""


def ruta_db() -> Path:
    """Ruta del archivo SQLite (`data/admin/admin.db`)."""
    from config import CONFIG_PATH
    ruta = CONFIG_PATH.parent / "data" / "admin" / "admin.db"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return ruta


@contextmanager
def conexion():
    """Conexión SQLite con filas tipo dict y commit/rollback automático."""
    with _LOCK:
        con = sqlite3.connect(str(ruta_db()), timeout=15)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()


def init_db() -> None:
    """Crea el esquema si no existe (idempotente)."""
    with conexion() as con:
        con.executescript(ESQUEMA)


def hay_usuarios() -> bool:
    """True si ya existe al menos un usuario (para el bootstrap del primer admin)."""
    init_db()
    with conexion() as con:
        fila = con.execute("SELECT COUNT(*) AS n FROM usuarios").fetchone()
        return fila["n"] > 0
