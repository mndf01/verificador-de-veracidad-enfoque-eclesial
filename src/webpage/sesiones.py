"""Almacén en memoria de las sesiones de chat web.

Cada navegador recibe una cookie con un identificador aleatorio que apunta a una
`SesionChat` (la misma clase que usa el chat de terminal). Las sesiones inactivas
se cierran pasado `TTL_SEGUNDOS`, liberando el PDF y su colección efímera.

Es deliberadamente simple: cuando se agregue el login, la clave de sesión pasará
a ser el usuario autenticado y este módulo es el único punto a cambiar.
"""
from __future__ import annotations

import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.cli.chat import SesionChat

TTL_SEGUNDOS = 2 * 60 * 60     # 2 h sin actividad → la sesión se descarta


@dataclass
class SesionWeb:
    """Envoltorio de `SesionChat` con lo que solo necesita la web."""
    id: str
    chat: SesionChat = field(default_factory=SesionChat)
    ultimo_acceso: float = field(default_factory=time.monotonic)
    # Consultas enviadas y aún no evaluadas (id → texto). Permiten responder al
    # instante con la burbuja del usuario y evaluar en una segunda petición.
    pendientes: dict[str, str] = field(default_factory=dict)
    nombre_pdf: str | None = None
    _dir_tmp: Path | None = None

    def dir_tmp(self) -> Path:
        """Carpeta temporal propia de la sesión (para los PDF subidos)."""
        if self._dir_tmp is None:
            self._dir_tmp = Path(tempfile.mkdtemp(prefix=f"verificador_{self.id[:8]}_"))
        return self._dir_tmp

    def cerrar(self) -> None:
        self.chat.cerrar()
        if self._dir_tmp is not None:
            shutil.rmtree(self._dir_tmp, ignore_errors=True)
            self._dir_tmp = None


class AlmacenSesiones:
    def __init__(self, ttl: float = TTL_SEGUNDOS):
        self._ttl = ttl
        self._sesiones: dict[str, SesionWeb] = {}
        self._lock = threading.Lock()

    def obtener(self, sesion_id: str | None) -> SesionWeb:
        """Devuelve la sesión del id dado, o crea una nueva si no existe."""
        self._purgar()
        with self._lock:
            sesion = self._sesiones.get(sesion_id) if sesion_id else None
            if sesion is None:
                sesion = SesionWeb(id=secrets.token_urlsafe(24))
                self._sesiones[sesion.id] = sesion
            sesion.ultimo_acceso = time.monotonic()
            return sesion

    def reiniciar(self, sesion_id: str | None) -> SesionWeb:
        """Cierra la sesión actual y abre una nueva."""
        with self._lock:
            vieja = self._sesiones.pop(sesion_id, None) if sesion_id else None
        if vieja is not None:
            vieja.cerrar()
        return self.obtener(None)

    def _purgar(self) -> None:
        limite = time.monotonic() - self._ttl
        with self._lock:
            caducadas = [s for s in self._sesiones.values() if s.ultimo_acceso < limite]
            for s in caducadas:
                del self._sesiones[s.id]
        for s in caducadas:
            s.cerrar()

    def cerrar_todas(self) -> None:
        with self._lock:
            todas = list(self._sesiones.values())
            self._sesiones.clear()
        for s in todas:
            s.cerrar()
