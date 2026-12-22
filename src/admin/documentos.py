"""Capa de servicio de documentos admin: alta, listado y baja.

Une los tres mundos: ingesta (PDF/URL/crawl), persistencia (SQLite) e índice
vectorial (`corpus_admin`). Cada alta deja una fila en `documentos` con su estado
y el número de fragmentos indexados.

Reglas:
  * Al eliminar, se borra del índice, del SQLite y el archivo PDF si lo hubiera.
  * El nivel de autoridad lo elige el administrador (validado contra los niveles
    canónicos del proyecto).
  * Los errores de ingesta se registran en la fila (estado `error`) y se informan.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import basedatos, corpus_admin, ingesta

log = logging.getLogger(__name__)

# Niveles válidos (mismos que la expansión dinámica y la escala J de la tesis).
NIVELES_VALIDOS = (0.33, 0.55, 0.66, 0.70, 0.85, 1.0)
CATEGORIA_DEFAULT = "Normativa Externa (carga dinámica)"


class ErrorDocumento(Exception):
    """Error de alta/baja con mensaje apto para el usuario."""


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validar_nivel(nivel: float) -> float:
    for v in NIVELES_VALIDOS:
        if abs(float(nivel) - v) < 1e-9:
            return v
    raise ErrorDocumento(f"Nivel de autoridad inválido. Valores: {list(NIVELES_VALIDOS)}.")


def _dir_pdf() -> Path:
    from config import CONFIG_PATH
    ruta = CONFIG_PATH.parent / "data" / "admin" / "pdf"
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def _fila_doc(doc_id: int, nombre: str, tipo: str, origen: str, nivel: float,
              categoria: str, fragmentos: int, estado: str, detalle: str, usuario: str) -> dict:
    return {
        "id": doc_id, "nombre": nombre, "tipo": tipo, "origen": origen,
        "nivel_autoridad": nivel, "categoria": categoria, "fragmentos": fragmentos,
        "estado": estado, "detalle": detalle, "creado_por": usuario, "creado_en": _ahora(),
    }


def _registrar(doc: dict) -> int:
    with basedatos.conexion() as con:
        cur = con.execute(
            "INSERT INTO documentos (nombre, tipo, origen, nivel_autoridad, categoria, "
            "fragmentos, estado, detalle, creado_por, creado_en) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (doc["nombre"], doc["tipo"], doc["origen"], doc["nivel_autoridad"], doc["categoria"],
             doc["fragmentos"], doc["estado"], doc["detalle"], doc["creado_por"], doc["creado_en"]),
        )
        return int(cur.lastrowid)


def _indexar(doc_id: int, doc: ingesta.DocumentoIngerido, nivel: float, categoria: str) -> int:
    return corpus_admin.indexar_documento(
        doc_id=doc_id, nombre=doc.nombre, fragmentos=doc.fragmentos,
        nivel_autoridad=nivel, categoria=categoria, url_origen=doc.origen,
    )


def _procesar_lote(documentos: list[ingesta.DocumentoIngerido], nivel: float,
                   categoria: str, usuario: str) -> list[dict]:
    """Indexa uno o varios documentos ingeridos y devuelve sus filas."""
    filas = []
    for doc in documentos:
        try:
            doc_id = _registrar(_fila_doc(0, doc.nombre, doc.tipo, doc.origen, nivel, categoria,
                                          0, "pendiente", "", usuario))
            n = _indexar(doc_id, doc, nivel, categoria)
            with basedatos.conexion() as con:
                con.execute("UPDATE documentos SET fragmentos = ?, estado = ?, detalle = ? WHERE id = ?",
                            (n, "ok", "; ".join(doc.advertencias)[:500], doc_id))
            filas.append(_fila_doc(doc_id, doc.nombre, doc.tipo, doc.origen, nivel, categoria,
                                   n, "ok", "; ".join(doc.advertencias)[:500], usuario))
        except Exception as e:
            log.exception("Fallo al indexar %s", doc.nombre)
            filas.append(_fila_doc(0, doc.nombre, doc.tipo, doc.origen, nivel, categoria,
                                   0, "error", str(e)[:500], usuario))
    return filas


def alta_pdf(datos: bytes, nombre: str, nivel_autoridad: float,
             categoria: str | None = None, usuario: str = "") -> dict:
    """Da de alta un PDF con texto nativo."""
    nivel = _validar_nivel(nivel_autoridad)
    categoria = (categoria or CATEGORIA_DEFAULT).strip()
    # El nombre lo envía el cliente: se descarta cualquier ruta (`../`, `C:\\...`).
    nombre = nombre.replace("\\", "/").rsplit("/", 1)[-1].strip() or "documento.pdf"
    if not nombre.lower().endswith(".pdf"):
        nombre = f"{nombre}.pdf"

    # Guarda el archivo en disco (fuera de git) para trazabilidad. En disco lleva un
    # identificador único: dos PDF con el mismo nombre no se pisan entre sí.
    destino = _dir_pdf() / f"{uuid.uuid4().hex}.pdf"
    try:
        destino.write_bytes(datos)
    except Exception as e:
        log.warning("No se pudo guardar el PDF en disco: %s", e)

    try:
        doc = ingesta.ingerir_pdf(datos, nombre)
    except Exception as e:
        doc_id = _registrar(_fila_doc(0, nombre, "pdf", str(destino), nivel, categoria,
                                      0, "error", str(e)[:500], usuario))
        return _fila_doc(doc_id, nombre, "pdf", str(destino), nivel, categoria,
                         0, "error", str(e)[:500], usuario)

    doc.origen = str(destino)
    return _procesar_lote([doc], nivel, categoria, usuario)[0]


def alta_url(url: str, nivel_autoridad: float, categoria: str | None = None,
             usuario: str = "", modo: str = "url", max_paginas: int = 10) -> list[dict]:
    """Da de alta una URL (una página) o un crawl acotado de un índice."""
    nivel = _validar_nivel(nivel_autoridad)
    categoria = (categoria or CATEGORIA_DEFAULT).strip()
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ErrorDocumento("La URL debe empezar con http:// o https://")

    try:
        if modo == "crawl":
            documentos = ingesta.ingerir_crawl(url, max_paginas=max_paginas)
        else:
            documentos = [ingesta.ingerir_url(url)]
    except Exception as e:
        doc_id = _registrar(_fila_doc(0, url, modo, url, nivel, categoria,
                                      0, "error", str(e)[:500], usuario))
        return [_fila_doc(doc_id, url, modo, url, nivel, categoria, 0, "error", str(e)[:500], usuario)]

    return _procesar_lote(documentos, nivel, categoria, usuario)


def listar() -> list[dict]:
    """Documentos admin registrados, más recientes primero."""
    basedatos.init_db()
    with basedatos.conexion() as con:
        filas = con.execute("SELECT * FROM documentos ORDER BY id DESC").fetchall()
    return [dict(f) for f in filas]


def obtener(doc_id: int) -> dict | None:
    basedatos.init_db()
    with basedatos.conexion() as con:
        fila = con.execute("SELECT * FROM documentos WHERE id = ?", (int(doc_id),)).fetchone()
    return dict(fila) if fila else None


def _borrar_pdf(doc_id: int, origen: str) -> None:
    """Borra el PDF guardado, salvo que esté fuera de su carpeta o lo use otro documento.

    Ambos casos solo se dan en altas antiguas, cuando el archivo se guardaba con el
    nombre original.
    """
    ruta = Path(origen).resolve()
    if ruta.parent != _dir_pdf().resolve():
        log.warning("No se borra %s: está fuera de la carpeta de PDF.", origen)
        return
    with basedatos.conexion() as con:
        compartido = con.execute("SELECT 1 FROM documentos WHERE origen = ? AND id <> ? LIMIT 1",
                                 (origen, int(doc_id))).fetchone()
    if compartido is None:
        ruta.unlink(missing_ok=True)


def eliminar(doc_id: int) -> bool:
    """Elimina un documento: índice + SQLite + archivo PDF (si lo hay)."""
    doc = obtener(doc_id)
    if doc is None:
        return False
    try:
        corpus_admin.eliminar_documento(doc_id)
    except Exception:
        log.exception("No se pudo eliminar del índice el documento %s", doc_id)

    origen = doc.get("origen") or ""
    if doc.get("tipo") == "pdf" and origen:
        try:
            _borrar_pdf(doc_id, origen)
        except Exception:
            log.warning("No se pudo borrar el archivo %s", origen)

    with basedatos.conexion() as con:
        con.execute("DELETE FROM documentos WHERE id = ?", (int(doc_id),))
    return True
