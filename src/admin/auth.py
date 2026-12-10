"""Autenticación del panel: contraseñas con scrypt (stdlib) y sesiones opacas.

Decisiones de diseño (producción):
  * Hash de contraseña con `hashlib.scrypt` + salt aleatorio por usuario. Sin
    dependencias externas y resistente a GPU (scrypt es memory-hard).
  * Sesiones con **token opaco aleatorio** almacenado en SQLite, con expiración.
    A diferencia de un JWT, el token se puede revocar (logout real / baneo) y no
    requiere secreto de firma ni librería.
  * El primer usuario registrado se crea como admin (bootstrap). Los siguientes
    requieren estar autenticado como admin.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from . import basedatos

# Parámetros de scrypt (coste de cómputo/memoria). n=2^14 es un equilibrio seguro.
_SCRYPT_N = 2 ** 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_DKLEN = 32

# Duración de la sesión.
DURACION_SESION = timedelta(hours=12)

# Longitud mínima de contraseña.
MIN_LARGO_PASSWORD = 10


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash(password: str, salt: bytes) -> str:
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_DKLEN
    ).hex()


class ErrorAuth(Exception):
    """Error de autenticación con mensaje apto para el usuario."""


def crear_usuario(usuario: str, password: str, creado_por: str = "") -> dict:
    """Crea un usuario. El primero del sistema es el admin inicial (bootstrap)."""
    usuario = (usuario or "").strip()
    if len(usuario) < 3:
        raise ErrorAuth("El usuario debe tener al menos 3 caracteres.")
    if len(password or "") < MIN_LARGO_PASSWORD:
        raise ErrorAuth(f"La contraseña debe tener al menos {MIN_LARGO_PASSWORD} caracteres.")

    basedatos.init_db()
    salt = secrets.token_bytes(16)
    try:
        with basedatos.conexion() as con:
            con.execute(
                "INSERT INTO usuarios (usuario, hash, salt, creado_en) VALUES (?, ?, ?, ?)",
                (usuario, _hash(password, salt), salt.hex(), _ahora()),
            )
            fila = con.execute("SELECT id, usuario, creado_en FROM usuarios WHERE usuario = ?",
                               (usuario,)).fetchone()
    except Exception as e:
        if "UNIQUE" in str(e):
            raise ErrorAuth(f"El usuario «{usuario}» ya existe.") from e
        raise
    return {"id": fila["id"], "usuario": fila["usuario"], "creado_en": fila["creado_en"]}


def verificar_credenciales(usuario: str, password: str) -> dict:
    """Verifica usuario/contraseña. Devuelve el usuario o lanza ErrorAuth."""
    basedatos.init_db()
    with basedatos.conexion() as con:
        fila = con.execute("SELECT * FROM usuarios WHERE usuario = ? AND activo = 1",
                           ((usuario or "").strip(),)).fetchone()
    if fila is None:
        raise ErrorAuth("Usuario o contraseña incorrectos.")
    esperado = fila["hash"]
    calculado = _hash(password or "", bytes.fromhex(fila["salt"]))
    if not hmac.compare_digest(esperado, calculado):
        raise ErrorAuth("Usuario o contraseña incorrectos.")
    return {"id": fila["id"], "usuario": fila["usuario"]}


def abrir_sesion(usuario_id: int) -> str:
    """Crea una sesión y devuelve el token opaco."""
    token = secrets.token_urlsafe(32)
    expira = datetime.now(timezone.utc) + DURACION_SESION
    with basedatos.conexion() as con:
        con.execute(
            "INSERT INTO sesiones (token, usuario_id, creado_en, expira_en) VALUES (?, ?, ?, ?)",
            (token, usuario_id, _ahora(), expira.isoformat()),
        )
    return token


def usuario_de_token(token: str) -> dict | None:
    """Devuelve el usuario dueño de un token válido (no expirado), o None."""
    if not token:
        return None
    basedatos.init_db()
    with basedatos.conexion() as con:
        fila = con.execute(
            "SELECT u.id, u.usuario, s.expira_en FROM sesiones s "
            "JOIN usuarios u ON u.id = s.usuario_id "
            "WHERE s.token = ? AND u.activo = 1",
            (token,),
        ).fetchone()
    if fila is None:
        return None
    try:
        if datetime.fromisoformat(fila["expira_en"]) < datetime.now(timezone.utc):
            cerrar_sesion(token)
            return None
    except ValueError:
        return None
    return {"id": fila["id"], "usuario": fila["usuario"]}


def cerrar_sesion(token: str) -> None:
    if not token:
        return
    with basedatos.conexion() as con:
        con.execute("DELETE FROM sesiones WHERE token = ?", (token,))


def limpiar_sesiones_expiradas() -> int:
    """Borra sesiones vencidas. Devuelve cuántas eliminó."""
    with basedatos.conexion() as con:
        cur = con.execute("DELETE FROM sesiones WHERE expira_en < ?", (_ahora(),))
        return cur.rowcount


def listar_usuarios() -> list[dict]:
    basedatos.init_db()
    with basedatos.conexion() as con:
        filas = con.execute(
            "SELECT id, usuario, creado_en, activo FROM usuarios ORDER BY id"
        ).fetchall()
    return [dict(f) for f in filas]
