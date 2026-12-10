"""Ingesta de documentos al corpus admin: PDF con texto, URL puntual y crawl acotado.

Tres modos:
  * `pdf`: recibe bytes de un PDF con texto nativo (sin OCR) y lo segmenta.
  * `url`: descarga una página. Si la URL sirve un PDF, se trata como PDF;
    si no, se extrae el texto y se segmenta igual que un documento.
  * `crawl`: dado un índice (p. ej. una página con enlaces a documentos), recorre
    enlaces del MISMO dominio hasta `max_paginas` y devuelve un documento por
    página. El crawl es acotado (profundidad 1) para no salirse del sitio.

Todos los modos devuelven una lista de `DocumentoIngerido`, cada uno con sus
fragmentos listos para `corpus_admin.indexar_documento()`.

No hace OCR: un PDF escaneado se rechaza con un mensaje claro (ver
`expansion_dinamica.errores`).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

log = logging.getLogger(__name__)

# Límites de seguridad en la descarga.
TIMEOUT_SEGUNDOS = 20
MAX_BYTES = 25 * 1024 * 1024
MAX_PAGINAS_CRAWL = 20
USER_AGENT = "VerificadorEclesial/1.0 (+panel admin)"


@dataclass
class DocumentoIngerido:
    """Un documento listo para indexar (uno por PDF o por página web)."""
    nombre: str
    origen: str                      # ruta o URL
    tipo: str                        # pdf | url | crawl
    fragmentos: list[dict] = field(default_factory=list)
    esquema: str = ""
    advertencias: list[str] = field(default_factory=list)


def _segmentar_texto(texto: str) -> tuple[list[dict], str, list[str]]:
    """Convierte texto plano en fragmentos usando el segmentador del proyecto."""
    from src.expansion_dinamica.segmentador import segmentar

    lineas = [(1, ln.strip()) for ln in texto.splitlines() if ln.strip()]
    if not lineas:
        return [], "ventanas", ["Sin texto utilizable."]
    res = segmentar(lineas)
    fragmentos = [
        {
            "texto": f.texto,
            "etiqueta": f.etiqueta,
            "id_norma": int(f.id_norma),
            "pagina_inicio": int(f.pagina_inicio),
            "pagina_fin": int(f.pagina_fin),
            "contexto": " > ".join(["Documento admin", f.contexto[0] if f.contexto else ""]).strip(" >"),
        }
        for f in res.fragmentos
    ]
    return fragmentos, res.esquema, list(res.advertencias)


def _segmentar_pdf(datos: bytes, nombre: str) -> tuple[list[dict], str, list[str], int]:
    """Procesa un PDF con texto nativo. Devuelve (fragmentos, esquema, avisos, páginas)."""
    from src.expansion_dinamica.procesamiento import procesar_pdf

    doc = procesar_pdf(datos, nombre=nombre)
    fragmentos = [
        {
            "texto": f.texto,
            "etiqueta": f.etiqueta,
            "id_norma": int(f.id_norma),
            "pagina_inicio": int(f.pagina_inicio),
            "pagina_fin": int(f.pagina_fin),
            "contexto": " > ".join(["Documento admin", nombre, *f.contexto]),
        }
        for f in doc.segmentacion.fragmentos
    ]
    return fragmentos, doc.segmentacion.esquema, list(doc.advertencias), doc.total_paginas


def ingerir_pdf(datos: bytes, nombre: str) -> DocumentoIngerido:
    """Ingiere un PDF ya en memoria."""
    fragmentos, esquema, avisos, _paginas = _segmentar_pdf(datos, nombre)
    if not fragmentos:
        raise ValueError("El PDF no produjo texto utilizable (¿es un escaneado sin OCR?).")
    return DocumentoIngerido(nombre=nombre, origen=nombre, tipo="pdf",
                             fragmentos=fragmentos, esquema=esquema, advertencias=avisos)


def _descargar(url: str) -> tuple[bytes, str]:
    """Descarga una URL. Devuelve (bytes, content_type)."""
    import requests

    resp = requests.get(url, timeout=TIMEOUT_SEGUNDOS,
                        headers={"User-Agent": USER_AGENT}, stream=True)
    resp.raise_for_status()
    content_type = (resp.headers.get("Content-Type") or "").lower()
    datos = resp.content[:MAX_BYTES]
    return datos, content_type


def ingerir_url(url: str, nombre: str | None = None) -> DocumentoIngerido:
    """Ingiere una URL: si sirve un PDF se procesa como PDF; si no, como texto."""
    datos, content_type = _descargar(url)
    es_pdf = "application/pdf" in content_type or urlparse(url).path.lower().endswith(".pdf")

    if es_pdf:
        nombre_doc = nombre or Path(urlparse(url).path).stem or "documento"
        fragmentos, esquema, avisos, _ = _segmentar_pdf(datos, nombre_doc)
        if not fragmentos:
            raise ValueError("El PDF de la URL no produjo texto utilizable.")
        return DocumentoIngerido(nombre=nombre_doc, origen=url, tipo="url",
                                 fragmentos=fragmentos, esquema=esquema, advertencias=avisos)

    from src.web_extractor import extraer_contenido_html

    html = datos.decode("utf-8", errors="replace")
    texto = extraer_contenido_html(html) or ""
    if not texto.strip():
        raise ValueError("No se pudo extraer texto de la página (vacía, bloqueada o requiere JS).")
    nombre_doc = nombre or _titulo_de(url)
    fragmentos, esquema, avisos = _segmentar_texto(texto)
    if not fragmentos:
        raise ValueError("La página no produjo fragmentos utilizables.")
    return DocumentoIngerido(nombre=nombre_doc, origen=url, tipo="url",
                             fragmentos=fragmentos, esquema=esquema, advertencias=avisos)


def _titulo_de(url: str) -> str:
    ruta = urlparse(url).path.rstrip("/")
    return ruta.rsplit("/", 1)[-1] or urlparse(url).netloc


def _enlaces_mismo_dominio(url: str, html: str) -> list[str]:
    """Enlaces internos del mismo dominio, sin anclas ni duplicados."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []
    base = urlparse(url)
    vistos, enlaces = set(), []
    soup = BeautifulSoup(html, "html.parser")
    for a in soup.find_all("a", href=True):
        destino = urljoin(url, a["href"])
        p = urlparse(destino)
        if p.scheme not in ("http", "https") or p.netloc != base.netloc:
            continue
        limpio = p._replace(fragment="").geturl()
        if limpio.rstrip("/") == url.rstrip("/") or limpio in vistos:
            continue
        vistos.add(limpio)
        enlaces.append(limpio)
    return enlaces


def ingerir_crawl(url: str, max_paginas: int = 10) -> list[DocumentoIngerido]:
    """Recorre un índice y devuelve un documento por página del mismo dominio.

    Profundidad 1: se ingiere la página índice y sus enlaces directos, hasta
    `max_paginas`. Pensado para índices con muchos subdocumentos (estilo
    vatican.va), sin salirse del sitio.
    """
    max_paginas = max(1, min(int(max_paginas), MAX_PAGINAS_CRAWL))
    datos, content_type = _descargar(url)
    if "application/pdf" in content_type:
        return [ingerir_url(url)]

    html = datos.decode("utf-8", errors="replace")
    enlaces = _enlaces_mismo_dominio(url, html)

    documentos: list[DocumentoIngerido] = []
    # La propia página índice también es contenido.
    try:
        doc_indice = ingerir_url(url)
        doc_indice.tipo = "crawl"
        documentos.append(doc_indice)
    except Exception as e:
        log.warning("No se pudo ingerir el índice %s: %s", url, e)

    for enlace in enlaces:
        if len(documentos) >= max_paginas:
            break
        try:
            doc = ingerir_url(enlace)
            doc.tipo = "crawl"
            documentos.append(doc)
        except Exception as e:
            log.info("Se omite %s: %s", enlace, e)

    if not documentos:
        raise ValueError("El crawl no obtuvo ningún documento utilizable.")
    return documentos
