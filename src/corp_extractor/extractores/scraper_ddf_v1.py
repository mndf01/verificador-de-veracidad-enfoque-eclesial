"""Scraper del Dicasterio para la Doctrina de la Fe (DDF / CDF - vatican.va).

Extrae los documentos doctrinales en español publicados en el índice oficial:
    https://www.vatican.va/roman_curia/congregations/cfaith/doc_doc_index_sp.htm

Soporta las dos plantillas HTML de vatican.va (clásica `/roman_curia/...` y
moderna `/content/romancuria/es/...`), detecta codificación UTF-8 / Windows-1252,
elimina menús de navegación y aparato de notas al pie, y segmenta por numerales
oficiales o por bloques de párrafos en documentos sin numerar.

Guarda la salida en Zona Bronze (`data/corp_extractor/raw/corpus_ddf_v1.json`).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from urllib.parse import urljoin, urldefrag

import requests
from bs4 import BeautifulSoup

# Permitir ejecución tanto como módulo (`python -m ...`) como script directo.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import obtener_configuraciones, resolver_ruta

INDEX_URL_DDF = "https://www.vatican.va/roman_curia/congregations/cfaith/doc_doc_index_sp.htm"
USER_AGENT = "Mozilla/5.0 (compatible; VerificadorEclesialETL/1.0)"
DEFAULT_TIMEOUT = 30

# Sufijos de otros idiomas en URLs clásicas de vatican.va que no deben colarse como español.
_SUFIJOS_NO_ES = re.compile(
    r"_(?:it|en|fr|ge|de|lt|la|po|pt|pl|hu|hr|nl|sk|sl|ar|be|cs|he|lv|sq|sw|uk|vi|zh)\.html?$",
    re.IGNORECASE,
)
_PREFIJOS_IDIOMA_NO_ES = re.compile(
    r"/content/romancuria/(?!es/)[a-z]{2}/",
    re.IGNORECASE,
)
_BARRA_IDIOMAS = re.compile(
    r"^\[\s*(?:AR|BE|CS|DE|EN|ES|FR|HE|HR|HU|IT|LA|LIT|LV|NL|PL|PT|SK|SL|SQ|SW|UK|VI|ZH)(?:_[A-Z]{2})?"
    r"(?:\s*[-–—|/]\s*[A-Z]{2,3}(?:_[A-Z]{2})?)+\s*\]$",
    re.IGNORECASE,
)
_BARRA_IDIOMAS_PREFIJO = re.compile(
    r"^\[\s*(?:AR|BE|CS|DE|EN|ES|FR|HE|HR|HU|IT|LA|LIT|LV|NL|PL|PT|SK|SL|SQ|SW|UK|VI|ZH)(?:_[A-Z]{2})?"
    r"(?:\s*[-–—|/]\s*[A-Z]{2,3}(?:_[A-Z]{2})?)+\s*\]\s*",
    re.IGNORECASE,
)
_LINEA_NOTA_PIE = re.compile(r"^(?:\[\s*(?:\d+|\*+)\s*\]|\(\s*(?:\d+|\*+)\s*\))\s+\S")
_INICIO_NOTAS = re.compile(r"^(?:NOTAS|NOTES|NOTA\s+BIBLIOGR[ÁA]FICA)\s*:?$", re.IGNORECASE)
_COPYRIGHT_PIE = re.compile(
    r"^(?:copyright\s*©|dicasterio para la comunicaci[óo]n|libreria editrice vaticana)$",
    re.IGNORECASE,
)
_RUIDO_NAVEGACION = re.compile(
    r"^(?:copyright\s*©|dicasterio para la comunicaci[óo]n|libreria editrice vaticana|"
    r"la\s+santa\s+sede|subir|volver|[íi]ndice|impresi[óo]n|compartir|buscar|p[áa]gina principal)$",
    re.IGNORECASE,
)
_ENCABEZADO_ORGANISMO = re.compile(
    r"^(?:(?:SAGRADA\s+)?(?:CONGREGACI[ÓO]N|DICASTERIO)\s+PARA\s+LA\s+DOCTRINA\s+DE\s+LA\s+FE\.?|"
    r"(?:SAGRADA\s+)?(?:CONGREGACI[ÓO]N|DICASTERIO)\.?|"
    r"PARA\s+LA\s+DOCTRINA\s+DE\s+LA\s+FE\.?|"
    r"\(texto\s+original\)\s*\(traducci[óo]n\))$",
    re.IGNORECASE,
)
_FIRMA_COLOFON = re.compile(
    r"^(?:ROMA,\s+EN\s+LA\s+SEDE|DADO\s+EN\s+ROMA|CIUDAD\s+DEL\s+VATICANO,\s+\d|"
    r"EL\s+SUMO\s+PONT[ÍI]FICE|SU\s+SANTIDAD\s+EL\s+PAPA|"
    r"APROBADO\s+POR\s+EL\s+SUMO\s+PONT[ÍI]FICE|"
    r"\+?\s*(?:V[ÍI]CTOR\s+MANUEL|JOSEPH|LUIS\s+F\.|GERHARD|WILLIAM|FRANJO)\s+CARD\.|"
    r"\+?\s*(?:TARCISIO\s+BERTONE|ANGELO\s+AMATO|J[ÉE]R[ÓÔ]ME\s+HAMER|ALBERTO\s+BOVONE|GIACOMO\s+MORANDI|LUIS\s+F\.\s+LADARIA)\b|"
    r"PREFECTO\b|SECRETARIO\b|ARZOBISPO\b|CARD\.\s+[A-ZÁÉÍÓÚÑ])",
    re.IGNORECASE,
)
_SEPARADOR_VISUAL = re.compile(r"^[_\-—─=]{8,}$")
_PATRON_FTN_REF = re.compile(r"^_?(?:ftnref|ednref)\d+[a-z]*$", re.IGNORECASE)
_PATRON_FTN_DEF = re.compile(r"^_?(?:ftn|edn)\d+[a-z]*$", re.IGNORECASE)
_PATRON_HREF_FTN_REF = re.compile(r"#_?(?:ftn|edn)\d+[a-z]*$", re.IGNORECASE)
_PATRON_HREF_FTN_DEF = re.compile(r"#_?(?:ftnref|ednref)\d+[a-z]*$", re.IGNORECASE)
_COPYRIGHT_INLINE = re.compile(
    r"(?:\s*Copyright\s*©\s*(?:Dicasterio\s+para\s+la\s+Comunicaci[óo]n|Libreria\s+Editrice\s+Vaticana).*$|"
    r"(?:\s+La\s+Santa\s+Sede){2,}\s*$)",
    re.IGNORECASE,
)
_ES_CITA_BIBLIO = re.compile(
    r"\b(?:Cfr?\.?|Ibid\.|AAS\s+\d|ASS\s+\d|Enc\.|Const\.\s*(?:ap\.|dogm\.|past\.)|Exhort\.|"
    r"Conc\.\s*(?:Ecum\.|Vat\.)|Carta\s+(?:Enc\.|Apost\.)|Instruc\.|Decl\.|Motu\s+Proprio|"
    r"L['’]Osservatore|CIC|CCE|Catecismo|nn?\.\s*\d+|pp?\.\s*\d+|p[áa]gs?\.\s*\d+|Ma\s+[IVX]+|"
    r"Editorial\s+[A-Z]|trad\.\s*it\.)\b",
    re.IGNORECASE,
)
_LINEA_NOTA_SIN_CORCHETE = re.compile(
    r"^(?:\d{1,3}\s+)?(?:Cfr?\.?|Ibid\.|Ma\s+[IVX]+|Carta\s+Enc\.|Juan\s+Pablo\s+II,\s*Carta|"
    r"Moral\s+de\s+Actitudes)\b",
    re.IGNORECASE,
)
_TIPOS_DOCUMENTO = (
    ("Declaración", re.compile(r"\bdeclaraci[óo]n\b", re.IGNORECASE)),
    ("Instrucción", re.compile(r"\binstrucci[óo]n\b", re.IGNORECASE)),
    ("Nota doctrinal", re.compile(r"\bnota\s+doctrinal\b", re.IGNORECASE)),
    ("Nota", re.compile(r"\bnota\b", re.IGNORECASE)),
    ("Decreto", re.compile(r"\bdecreto\b", re.IGNORECASE)),
    ("Notificación", re.compile(r"\bnotificaci[óo]n\b", re.IGNORECASE)),
    ("Carta circular", re.compile(r"\bcarta\s+circular\b", re.IGNORECASE)),
    ("Carta", re.compile(r"\bcarta\b", re.IGNORECASE)),
    ("Responsum", re.compile(r"\bresponsum\b|\brespuestas?\b", re.IGNORECASE)),
    ("Comunicado", re.compile(r"\bcomunicado\b", re.IGNORECASE)),
    ("Consideraciones", re.compile(r"\bconsideraciones\b", re.IGNORECASE)),
)


def decodificar_html(contenido: bytes) -> str:
    """Decodifica HTML de vatican.va preservando tildes y comillas tipográficas.

    Las páginas modernas de vatican.va envían UTF-8 aunque el header HTTP diga
    ISO-8859-1; las antiguas usan Windows-1252/ISO-8859-1. Se inspecciona el
    `<meta charset>` y se intenta UTF-8 estricto antes de caer en cp1252.
    """
    cabecera = contenido[:4096].decode("ascii", errors="ignore")
    m = re.search(r"charset\s*=\s*['\"]?\s*([A-Za-z0-9_\-]+)", cabecera, re.IGNORECASE)
    declarado = m.group(1).lower() if m else ""

    if "utf" in declarado:
        try:
            return contenido.decode("utf-8")
        except UnicodeDecodeError:
            return contenido.decode("cp1252", errors="replace")

    # Probar UTF-8 estricto primero: nunca decodifica falsamente texto latin-1 con tildes.
    try:
        return contenido.decode("utf-8")
    except UnicodeDecodeError:
        return contenido.decode("cp1252", errors="replace")


def limpiar_espacios_puntuacion(texto: str) -> str:
    """Normaliza espacios, comillas, puntuación y bytes de control heredados de páginas antiguas."""
    # Repara artefactos de doble codificación Windows-1252 propios de páginas antiguas de vatican.va
    # (p. ej. `&Acirc;\x85` -> `…` y `LÂÂÂ’Osservatore` -> `L’Osservatore`).
    texto = re.sub(r"Â+([\x80-\x9f])", r"\1", texto)
    texto = re.sub(r"Â+(?=[’‘“”…\)\.,;:\s]|$)", "", texto)
    texto = (
        texto.replace("\x85", "…")
        .replace("\x91", "'")
        .replace("\x92", "'")
        .replace("\x93", "'")
        .replace("\x94", "'")
        .replace("\x96", "–")
        .replace("\x97", "—")
    )
    texto = re.sub(r"[\x80-\x9f]", "", texto)
    texto = texto.replace("\u00a0", " ").replace('"', "'")
    texto = re.sub(r"\s+", " ", texto)
    texto = re.sub(r"\s+([.,:;!?\)\]»”’])", r"\1", texto)
    texto = re.sub(r"([\({\[«“‘])\s+", r"\1", texto)
    return texto.strip()


def inferir_tipo_documento(titulo: str) -> str:
    """Inferencia ligera del género documental (Declaración, Instrucción, Nota, ...)."""
    for nombre, patron in _TIPOS_DOCUMENTO:
        if patron.search(titulo):
            return nombre
    return "Documento"


def es_url_espanol_ddf(url: str, etiquetado_espanol: bool = False) -> bool:
    """Valida que una URL corresponda a un documento HTML en español de vatican.va.

    Si `etiquetado_espanol=True` (el enlace está rotulado literalmente 'Español' en
    el índice oficial), se aceptan URLs sin sufijo `_sp` (como `Lettera-Francesco-al-Prefetto.html`)
    siempre que no lleven un sufijo o ruta de otro idioma (`_it`, `_en`, `/it/`, ...).
    """
    url_limpia = url.strip()
    url_lower = url_limpia.lower()
    if "vatican.va" not in url_lower:
        return False
    if any(ext in url_lower for ext in (".pdf", ".doc", ".docx", ".mp3", ".mp4", "youtube.com", "youtu.be")):
        return False
    if "index" in url_lower or "abbreviations" in url_lower:
        return False

    sin_frag, frag = urldefrag(url_limpia)
    sin_frag_lower = sin_frag.lower()

    # Descartar enlaces mal etiquetados en el índice que apuntan a otro idioma.
    if _SUFIJOS_NO_ES.search(sin_frag_lower) or _PREFIJOS_IDIOMA_NO_ES.search(sin_frag_lower):
        return False

    if sin_frag_lower.endswith(("_sp.html", "_sp.htm")):
        return True
    if "/es/" in sin_frag_lower and sin_frag_lower.endswith((".html", ".htm")):
        return True
    if frag.lower() == "es" and sin_frag_lower.endswith((".html", ".htm")):
        return True
    if etiquetado_espanol and sin_frag_lower.endswith((".html", ".htm")):
        return True
    return False


def normalizar_url_vatican(url: str) -> str:
    """Normaliza esquema HTTPS y elimina anclas decorativas salvo `#es`."""
    url = url.strip()
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    base, frag = urldefrag(url)
    if frag.lower() == "es":
        return f"{base}#es"
    return base


def parsear_indice_ddf(html_indice: str, url_base: str = INDEX_URL_DDF) -> list[dict]:
    """Extrae la lista deduplicada de documentos en español del índice del DDF."""
    soup = BeautifulSoup(html_indice, "html.parser")
    documentos: list[dict] = []
    urls_vistas: set[str] = set()

    for li in soup.find_all("li"):
        enlaces_directos = [
            a for a in li.find_all("a", href=True)
            if a.find_parent("li") == li
        ]
        if not enlaces_directos:
            continue

        url_elegida = None
        # Prioridad 1: enlace explícitamente rotulado "Español" que no apunte a otro idioma.
        for a in enlaces_directos:
            etiqueta = " ".join(a.get_text(" ", strip=True).split()).lower()
            if etiqueta == "español":
                candidata = normalizar_url_vatican(urljoin(url_base, a["href"]))
                if es_url_espanol_ddf(candidata, etiquetado_espanol=True):
                    url_elegida = candidata
                    break

        # Prioridad 2: cualquier enlace directo del <li> cuya URL sea español de vatican.va.
        if not url_elegida:
            for a in enlaces_directos:
                candidata = normalizar_url_vatican(urljoin(url_base, a["href"]))
                if es_url_espanol_ddf(candidata):
                    url_elegida = candidata
                    break

        if not url_elegida or url_elegida in urls_vistas:
            continue

        # Extraer el título limpio sin sub-listas ni corchetes de idiomas.
        li_clon = BeautifulSoup(str(li), "html.parser").li
        for sub in li_clon.find_all(["ul", "ol"]):
            sub.decompose()
        texto_bruto = " ".join(li_clon.get_text(" ", strip=True).split())
        titulo = texto_bruto.split("[")[0].strip(" -–—:;.\u00a0")
        titulo = limpiar_espacios_puntuacion(titulo)
        if not titulo:
            titulo = url_elegida.rsplit("/", 1)[-1]

        urls_vistas.add(url_elegida)
        documentos.append({
            "titulo": titulo,
            "tipo_documento": inferir_tipo_documento(titulo),
            "url": url_elegida,
        })

    return documentos


def _seleccionar_contenedor_principal(soup: BeautifulSoup) -> BeautifulSoup:
    """Aísla el bloque de contenido real en plantillas modernas y clásicas de vatican.va."""
    # Plantilla moderna (/content/romancuria/es/...)
    for selector in (
        ("div", {"class": re.compile(r"\bdocumento\b", re.IGNORECASE)}),
        ("div", {"class": re.compile(r"\btesto\b", re.IGNORECASE)}),
        ("div", {"class": re.compile(r"\bvaticanrichtext\b", re.IGNORECASE)}),
    ):
        bloques = soup.find_all(*selector)
        if bloques:
            # Si hay varios bloques `vaticanrichtext`, quedarse con el más extenso.
            mejor = max(bloques, key=lambda b: len(b.get_text(" ", strip=True)))
            if len(mejor.get_text(" ", strip=True)) >= 200:
                return mejor

    return soup.body or soup


def _aislar_seccion_idioma_es(html_crudo: str, url: str) -> str:
    """En boletines multilingües de Sala Stampa (`...html#es`), aísla solo la traducción española."""
    if not url.lower().endswith("#es"):
        return html_crudo
    m_ini = re.search(r"<a\s+[^>]*(?:name|id)\s*=\s*['\"]?es['\"]?[^>]*>", html_crudo, re.IGNORECASE)
    if not m_ini:
        return html_crudo
    resto = html_crudo[m_ini.end():]
    m_fin = re.search(
        r"<a\s+[^>]*(?:name|id)\s*=\s*['\"]?(?:it|en|fr|de|pt|pl)['\"]?[^>]*>|\[0*\d+-ES\.\d+\]",
        resto,
        re.IGNORECASE,
    )
    return resto[: m_fin.start()] if m_fin else resto


def _es_bloque_indice_interno(tag) -> bool:
    """Detecta párrafos/ítems que son exclusivamente enlaces internos `<a href="#...">` de un índice."""
    enlaces = tag.find_all("a", href=True)
    if not enlaces:
        return False
    # Ignorar si algún enlace es externo o nota al pie
    enlaces_internos = [
        a for a in enlaces
        if (a.get("href") or "").startswith("#")
        and not _PATRON_HREF_FTN_REF.search(a.get("href") or "")
        and not _PATRON_HREF_FTN_DEF.search(a.get("href") or "")
    ]
    if not enlaces_internos:
        return False
    # Si al quitar los enlaces internos no queda prosa real (solo números, romanos, viñetas y espacios),
    # el bloque pertenece a una tabla de contenidos (inicial o final).
    clon = BeautifulSoup(str(tag), "html.parser")
    for a in clon.find_all("a", href=True):
        href = a.get("href") or ""
        if href.startswith("#") and not _PATRON_HREF_FTN_REF.search(href):
            a.decompose()
    restante = re.sub(r"[\s\dIVXLC\.\-–—•·:;()\[\]]+", "", clon.get_text(" ", strip=True))
    return len(restante) == 0


def _eliminar_ruido_dom(contenedor: BeautifulSoup) -> None:
    """Remueve scripts, estilos, menús, índices internos y aparato de notas Word/HTML."""
    for tag in contenedor.find_all(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
        tag.decompose()
    for div in contenedor.find_all(
        ["div", "section"],
        class_=re.compile(r"(?:share|menu|search|policy|headerpdf|nav|breadcrumb|dropdown)", re.IGNORECASE),
    ):
        div.decompose()
    # Bloques de notas al pie exportados por MS Word (<div id="ftn1">...)
    for div in contenedor.find_all("div", id=_PATRON_FTN_DEF):
        div.decompose()
    # Párrafos que contienen definiciones de nota Word (<a name="_ftn1"> o <a href="#_ftnref1">).
    # Nunca descomponer contenedores globales como `<div id="corpo">` o `WordSection1`.
    for a in list(contenedor.find_all("a")):
        if a.attrs is None:
            continue
        name = a.get("name") or ""
        href = a.get("href") or ""
        if _PATRON_FTN_DEF.match(name) or _PATRON_HREF_FTN_DEF.search(href):
            bloque = a.find_parent(["p", "li"])
            if bloque is None:
                div_padre = a.find_parent("div")
                if (
                    div_padre is not None
                    and div_padre is not contenedor
                    and (div_padre.get("id") or "").lower() not in {"corpo", "documento", "content", "main"}
                    and len(div_padre.find_all("p")) <= 2
                    and len(div_padre.get_text(" ", strip=True)) < 1500
                ):
                    bloque = div_padre
            if bloque is not None and bloque is not contenedor:
                bloque.decompose()
            else:
                a.decompose()
        elif _PATRON_FTN_REF.match(name) or _PATRON_HREF_FTN_REF.search(href):
            a.decompose()

    # Quitar párrafos de notas al pie clásicos que abren con `<sup>N</sup>` + referencia bibliográfica.
    todos_p = list(contenedor.find_all("p"))
    umbral_mitad = len(todos_p) // 2
    for idx_p, p in enumerate(todos_p):
        if p.attrs is None:
            continue
        if _es_bloque_indice_interno(p):
            p.decompose()
            continue
        if idx_p >= umbral_mitad:
            primer_hijo = next((c for c in p.children if not (isinstance(c, str) and not c.strip())), None)
            if getattr(primer_hijo, "name", None) == "sup" and re.match(r"^\d{1,3}$", primer_hijo.get_text(strip=True)):
                if _ES_CITA_BIBLIO.search(p.get_text(" ", strip=True)):
                    p.decompose()

    for sup in contenedor.find_all("sup"):
        if sup.attrs is not None:
            sup.decompose()


def _extraer_lineas_limpias(html_crudo: str, url: str = "") -> list[str]:
    """Convierte el contenedor principal de un documento DDF en párrafos limpios sin notas al pie."""
    html_filtrado = _aislar_seccion_idioma_es(html_crudo, url)
    soup_inicial = BeautifulSoup(html_filtrado, "html.parser")
    contenedor = _seleccionar_contenedor_principal(soup_inicial)
    _eliminar_ruido_dom(contenedor)

    html_cuerpo = str(contenedor)
    # 1. Colapsar saltos de línea del código fuente HTML (que en HTML son espacios, no fin de párrafo).
    html_cuerpo = re.sub(r"[\r\n\t]+", " ", html_cuerpo)
    # 2. Convertir únicamente fronteras reales de bloque HTML en saltos de línea.
    html_cuerpo = re.sub(r"<hr\b[^>]*>", "\n__HR_SEP__\n", html_cuerpo, flags=re.IGNORECASE)
    html_cuerpo = re.sub(r"</?(?:p|div|h[1-6]|li|tr|blockquote)\b[^>]*>", "\n", html_cuerpo, flags=re.IGNORECASE)
    html_cuerpo = re.sub(r"<br\s*/?>", "\n", html_cuerpo, flags=re.IGNORECASE)

    soup_texto = BeautifulSoup(html_cuerpo, "html.parser")
    texto = soup_texto.get_text(separator=" ")

    lineas_crudas: list[str] = []
    for linea in texto.split("\n"):
        l = re.sub(r"\s+", " ", linea.replace("\u00a0", " ")).strip()
        if not l:
            continue
        if _SEPARADOR_VISUAL.match(l):
            lineas_crudas.append("__HR_SEP__")
        else:
            lineas_crudas.append(l)

    # 3. Cortar notas al pie ANTES de eliminar marcadores `[1]` inline.
    lineas_filtradas: list[str] = []
    total_crudas = len(lineas_crudas)
    for idx, linea in enumerate(lineas_crudas):
        en_tramo_final = idx >= int(total_crudas * 0.55)

        if linea == "__HR_SEP__":
            siguientes = [x for x in lineas_crudas[idx + 1: idx + 6] if x != "__HR_SEP__"]
            # Nunca cortar tras un <hr> decorativo al comienzo ni tras una Presentación intermedia
            # (p. ej. Gestis verbisque). Solo cortar en el tramo final o ante Copyright explícito.
            if len(lineas_filtradas) >= 1 and siguientes and (
                _COPYRIGHT_PIE.match(siguientes[0])
                or (
                    en_tramo_final
                    and (
                        _LINEA_NOTA_PIE.match(siguientes[0])
                        or _INICIO_NOTAS.match(siguientes[0])
                        or _ES_CITA_BIBLIO.search(siguientes[0])
                    )
                )
                or (
                    len(lineas_filtradas) <= 6
                    and _LINEA_NOTA_PIE.match(siguientes[0])
                    and _ES_CITA_BIBLIO.search(siguientes[0])
                    and (idx >= total_crudas - 8)
                )
            ):
                break
            continue

        # El encabezado "NOTAS" solo corta al aparato de notas al pie si ya pasó el título/índice inicial.
        if _INICIO_NOTAS.match(linea) and len(lineas_filtradas) >= 5:
            siguientes = [x for x in lineas_crudas[idx + 1: idx + 4] if x != "__HR_SEP__"]
            es_bloque_notas = (
                not siguientes
                or _LINEA_NOTA_PIE.match(siguientes[0])
                or bool(re.match(r"^(?:\d+[\.\)]\s+|Cf\.|AAS\b)", siguientes[0]))
                or en_tramo_final
            )
            if es_bloque_notas:
                break

        # Distinguir notas `[1] Cf. ...` de artículos normativos numerados como `[1] Por una causa justa...`
        # (Decreto Cum Sanctissima): solo cortar si parecen citas bibliográficas o cierran el documento.
        if _LINEA_NOTA_PIE.match(linea) and len(lineas_filtradas) >= 3:
            siguientes = [x for x in lineas_crudas[idx + 1: idx + 4] if x != "__HR_SEP__"]
            ventana = [linea] + siguientes[:2]
            parece_biblio = any(_ES_CITA_BIBLIO.search(v) for v in ventana)
            if parece_biblio and (not siguientes or any(_LINEA_NOTA_PIE.match(s) for s in siguientes)):
                if en_tramo_final or (idx >= total_crudas - 6):
                    break
                # Nota intermedia entre Presentación y Documento principal: omitir la nota sin cortar.
                continue

        # Bloque final de notas sin corchetes (p. ej. `52 Cfr. Ma II/1...` o `Cf Juan Pablo II... AAS...`).
        if en_tramo_final and _LINEA_NOTA_SIN_CORCHETE.match(linea) and _ES_CITA_BIBLIO.search(linea):
            siguientes = [x for x in lineas_crudas[idx + 1: idx + 4] if x != "__HR_SEP__"]
            if not siguientes or any(_ES_CITA_BIBLIO.search(s) for s in siguientes):
                break

        # En el cierre del documento (tras >= 6 párrafos), si aparece una firma de Prefecto/Secretario
        # seguida inmediatamente por líneas que INICIAN como notas bibliográficas (p. ej. `Cf Juan Pablo II...`
        # en collaboration_sp.html o `1 Moral de Actitudes...` en vidal_sp.html), cortamos antes de las firmas.
        if (
            len(lineas_filtradas) >= 6
            and len(linea) < 95
            and _FIRMA_COLOFON.match(linea)
            and not re.search(r"\bprefecto\s+(?:del\s+dicasterio|de\s+la\s+congregaci[óo]n)\b", linea, re.IGNORECASE)
        ):
            siguientes = [x for x in lineas_crudas[idx + 1: idx + 6] if x != "__HR_SEP__"]
            if siguientes and any(
                _LINEA_NOTA_SIN_CORCHETE.match(s)
                or _LINEA_NOTA_PIE.match(s)
                or (re.match(r"^\d{1,3}\s+[A-ZÁÉÍÓÚÑ]", s) and _ES_CITA_BIBLIO.search(s))
                for s in siguientes
            ):
                break

        if _BARRA_IDIOMAS.match(linea) or _RUIDO_NAVEGACION.match(linea):
            continue
        if _ENCABEZADO_ORGANISMO.match(linea):
            continue
        if re.match(r"^Traduzione\s+in\s+lingua\s+spagnola$", linea, re.IGNORECASE):
            continue

        # Quitar barra de idiomas, copyright/logo pegado al cierre y llamadas `[1]` inline (excepto
        # cuando `[1]` abre un artículo normativo real al comienzo de línea).
        limpia = _BARRA_IDIOMAS_PREFIJO.sub("", linea)
        limpia = _COPYRIGHT_INLINE.sub("", limpia)
        limpia = _COPYRIGHT_INLINE.sub("", limpia)
        if re.match(r"^\[\s*\d+\s*\]\s+", limpia):
            limpia = re.sub(r"(?<!^)\[\s*(?:\d+|\*+)\s*\]", "", limpia)
        else:
            limpia = re.sub(r"\[\s*(?:\d+|\*+)\s*\]", "", limpia)
        limpia = re.sub(r"\s{2,}", " ", limpia).strip()
        if limpia:
            lineas_filtradas.append(limpia)

    # 4. Recortar firmas/colofón protocolares solo en el cierre del documento.
    while lineas_filtradas and len(lineas_filtradas[-1]) < 200 and _FIRMA_COLOFON.match(lineas_filtradas[-1]):
        lineas_filtradas.pop()

    return lineas_filtradas


def _detectar_es_numerado(lineas: list[str]) -> bool:
    """Determina si el documento tiene una secuencia genuina de numerales (1., 2., 3., ...)."""
    vistos: list[int] = []
    for linea in lineas:
        m = re.match(r"^(\d{1,3})\.(?:\s+|(?=[A-ZÁÉÍÓÚÑ«“\"¿¡])|$)(.*)", linea)
        if not m:
            continue
        num = int(m.group(1))
        resto = m.group(2).strip()
        # Evitar falsos positivos como fechas ("1. de noviembre") o años.
        if num == 0 or num > 400:
            continue
        if re.match(r"^(?:de\s+[a-záéíóú]+|º|ª)\b", resto, re.IGNORECASE):
            continue
        if not vistos:
            if num == 1:
                vistos.append(1)
        elif vistos[-1] < num <= vistos[-1] + 2:
            vistos.append(num)
            if len(vistos) >= 3:
                return True
    return False


def _es_subtitulo(linea: str, titulo_doc: str) -> bool:
    """Reconoce encabezados de sección internos sin confundir versos o citas en minúscula."""
    if len(linea) > 140 or len(linea) < 3:
        return False
    # Una línea que empieza en minúscula o contiene elipsis editorial `[…]` es continuación/verso, no título.
    if linea[0].islower() or "[…]" in linea or "[...]" in linea:
        return False
    if linea.lower() in titulo_doc.lower() or titulo_doc.lower() in linea.lower():
        return False
    if re.match(r"^(?:[IVXLC]+\.\s+|CAP[ÍI]TULO\b|SECCI[ÓO]N\b|PARTE\b|INTRODUCCI[ÓO]N\b|CONCLUSI[ÓO]N\b)", linea, re.IGNORECASE):
        return True
    if not re.search(r"[.:;!?\)\]\»”’]$", linea) and len(linea.split()) >= 2 and not linea.startswith(("«", "“", "'", '"')):
        return True
    return False


def _emitir_fragmentos_controlados(
    fragmentos: list[dict],
    parrafos: list[str],
    numeral_id: int | str,
    contexto: str,
    tipo_documento: str,
    url: str,
    max_chars: int = 2400,
) -> None:
    """Emite uno o varios sub-fragmentos sin truncar texto ni generar bloques gigantes (>2400 chars).

    Los numerales de tamaño estándar (<= 2400 chars) se emiten intactos con su `numeral_id`
    original. Solo si un numeral o capítulo sin numerar agrupa decenas de párrafos
    (p. ej. Samaritanus bonus o Donum vitae), se subdivide respetando fronteras de párrafo
    en partes `N.1`, `N.2`, ... aptas para el modelo de embeddings.
    """
    limpios = [limpiar_espacios_puntuacion(p) for p in parrafos]
    limpios = [p for p in limpios if p]
    if not limpios:
        return

    completo = limpiar_espacios_puntuacion(" ".join(limpios))
    if len(completo) < 25:
        return
    # Descartar migajas breves que sean únicamente firma protocolar o nombre parcial del organismo.
    if len(completo) < 85 and (_FIRMA_COLOFON.match(completo) or _ENCABEZADO_ORGANISMO.match(completo)):
        return

    if len(completo) <= max_chars:
        fragmentos.append({
            "numeral_id": numeral_id,
            "contexto_jerarquico": contexto,
            "texto": completo,
            "tipo_documento": tipo_documento,
            "url_origen": url,
        })
        return

    # Subdividir por fronteras de párrafo (y si un solo párrafo es enorme, por oraciones).
    unidades: list[str] = []
    for p in limpios:
        if len(p) <= max_chars:
            unidades.append(p)
        else:
            oraciones = re.split(r"(?<=[.!?;])\s+", p)
            unidades.extend(o for o in oraciones if o.strip())

    bloques: list[str] = []
    actual: list[str] = []
    len_actual = 0
    objetivo = int(max_chars * 0.72)

    for u in unidades:
        if actual and (len_actual + len(u) + 1) > objetivo:
            bloques.append(limpiar_espacios_puntuacion(" ".join(actual)))
            actual = [u]
            len_actual = len(u)
        else:
            actual.append(u)
            len_actual += len(u) + 1
    if actual:
        bloques.append(limpiar_espacios_puntuacion(" ".join(actual)))

    if len(bloques) == 1:
        fragmentos.append({
            "numeral_id": numeral_id,
            "contexto_jerarquico": contexto,
            "texto": bloques[0],
            "tipo_documento": tipo_documento,
            "url_origen": url,
        })
        return

    for parte_idx, texto_bloque in enumerate(bloques, start=1):
        if len(texto_bloque) < 25:
            continue
        fragmentos.append({
            "numeral_id": f"{numeral_id}.{parte_idx}",
            "contexto_jerarquico": contexto,
            "texto": texto_bloque,
            "tipo_documento": tipo_documento,
            "url_origen": url,
        })


def _segmentar_por_numerales(
    lineas: list[str],
    contexto_base: str,
    titulo_doc: str,
    tipo_documento: str,
    url: str,
) -> list[dict]:
    """Segmenta documentos DDF que poseen numerales oficiales (1., 2., 3., ...)."""
    fragmentos: list[dict] = []
    contexto_actual = contexto_base
    current_id: int | None = None
    current_text: list[str] = []

    def volcar():
        if not current_text or current_id is None:
            return
        _emitir_fragmentos_controlados(
            fragmentos,
            current_text,
            numeral_id=current_id,
            contexto=contexto_actual,
            tipo_documento=tipo_documento,
            url=url,
        )

    for linea in lineas:
        # Omitir repetición literal del título al inicio del HTML.
        if current_id is None and (
            linea.lower() in titulo_doc.lower()
            or (len(linea) < 160 and re.match(r"^(?:DECLARACI[ÓO]N|INSTRUCCI[ÓO]N|NOTA\s+DOCTRINAL|CARTA|DECRETO|NOTIFICACI[ÓO]N)\b", linea, re.IGNORECASE) and not linea.endswith("."))
        ):
            continue

        m = re.match(r"^(\d{1,3})\.(?:\s+|(?=[A-ZÁÉÍÓÚÑ«“\"¿¡])|$)(.*)", linea)
        if m:
            num = int(m.group(1))
            resto = m.group(2).strip()
            es_fecha = bool(re.match(r"^(?:de\s+[a-záéíóú]+|º|ª)\b", resto, re.IGNORECASE))
            valido = (
                not es_fecha
                and 1 <= num <= 400
                and (
                    (current_id is None and num == 1)
                    or (current_id is not None and current_id < num <= current_id + 3)
                )
            )
            if valido:
                volcar()
                current_id = num
                current_text = [resto] if resto else []
                continue

        if _es_subtitulo(linea, titulo_doc):
            # Solo actualizar el subtítulo del contexto; no partir en dos el numeral ya abierto
            # si aparece un verso o cita sin punto final en medio del mismo numeral.
            if not current_text or re.match(r"^(?:[IVXLC]+\.\s+|CAP[ÍI]TULO\b|SECCI[ÓO]N\b|PARTE\b|CONCLUSI[ÓO]N\b)", linea, re.IGNORECASE):
                if current_text and current_id is not None:
                    volcar()
                    current_text = []
                subtitulo = limpiar_espacios_puntuacion(linea).rstrip(":")
                contexto_actual = f"{contexto_base} > {subtitulo}"
                continue
            current_text.append(linea)
            continue

        if current_id is not None:
            current_text.append(linea)
        else:
            # Párrafo introductorio previo al numeral 1 (ej. preámbulo de Gravis vulneris).
            if len(linea) >= 40:
                current_id = 0
                current_text.append(linea)

    volcar()
    return fragmentos


def _segmentar_por_parrafos(
    lineas: list[str],
    contexto_base: str,
    titulo_doc: str,
    tipo_documento: str,
    url: str,
    palabras_objetivo: int = 180,
) -> list[dict]:
    """Segmenta documentos DDF sin numerales agrupando párrafos coherentes."""
    fragmentos: list[dict] = []
    contexto_actual = contexto_base
    acumulado: list[str] = []
    palabras_acum = 0
    seq_id = 1

    def volcar():
        nonlocal seq_id, acumulado, palabras_acum
        if not acumulado:
            return
        antes = len(fragmentos)
        _emitir_fragmentos_controlados(
            fragmentos,
            acumulado,
            numeral_id=seq_id,
            contexto=contexto_actual,
            tipo_documento=tipo_documento,
            url=url,
        )
        if len(fragmentos) > antes:
            seq_id += 1
        acumulado = []
        palabras_acum = 0

    for linea in lineas:
        if linea.lower() in titulo_doc.lower() and not acumulado:
            continue
        if _es_subtitulo(linea, titulo_doc):
            volcar()
            subtitulo = limpiar_espacios_puntuacion(linea).rstrip(":")
            contexto_actual = f"{contexto_base} > {subtitulo}"
            continue

        n_pal = len(linea.split())
        if acumulado and (palabras_acum + n_pal) > palabras_objetivo and palabras_acum >= 60:
            volcar()
        acumulado.append(linea)
        palabras_acum += n_pal

    volcar()
    return fragmentos


def parsear_html_ddf(
    html_crudo: str,
    url: str,
    titulo_documento: str,
    tipo_documento: str | None = None,
) -> list[dict]:
    """Función pura de parseo HTML → lista de fragmentos del DDF (testeable sin red)."""
    tipo = tipo_documento or inferir_tipo_documento(titulo_documento)
    contexto_base = f"Dicasterio para la Doctrina de la Fe > {tipo} > {titulo_documento}"
    lineas = _extraer_lineas_limpias(html_crudo, url=url)
    if not lineas:
        return []

    if _detectar_es_numerado(lineas):
        return _segmentar_por_numerales(lineas, contexto_base, titulo_documento, tipo, url)
    return _segmentar_por_parrafos(lineas, contexto_base, titulo_documento, tipo, url)


def obtener_enlaces_ddf(
    url_indice: str = INDEX_URL_DDF,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[dict]:
    """Descarga y parsea el índice oficial de documentos en español del DDF."""
    print("[*] Analizando el índice del Dicasterio para la Doctrina de la Fe...")
    cliente = session or requests.Session()
    resp = cliente.get(url_indice, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if resp.status_code != 200:
        raise ConnectionError(f"Fallo HTTP {resp.status_code} al acceder al índice DDF: {url_indice}")

    html = decodificar_html(resp.content)
    documentos = parsear_indice_ddf(html, url_base=url_indice)
    print(f"[*] Se detectaron {len(documentos)} documentos únicos en español del DDF.\n")
    return documentos


def extraer_documento_ddf(
    url: str,
    titulo_documento: str,
    tipo_documento: str | None = None,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[dict]:
    """Descarga y extrae los fragmentos de un documento individual del DDF."""
    cliente = session or requests.Session()
    resp = cliente.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if resp.status_code != 200:
        raise ConnectionError(f"Fallo HTTP {resp.status_code} en: {url}")

    html = decodificar_html(resp.content)
    return parsear_html_ddf(html, url=url, titulo_documento=titulo_documento, tipo_documento=tipo_documento)


def ejecutar_scraping_ddf(
    url_indice: str = INDEX_URL_DDF,
    limite_documentos: int | None = None,
    pausa_segundos: float = 0.4,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[list[dict], list[dict]]:
    """Ejecuta el scraping completo (o acotado) de documentos en español del DDF.

    Retorna `(fragmentos, errores)` para no perder el avance si un enlace aislado falla.
    """
    session = requests.Session()
    documentos = obtener_enlaces_ddf(url_indice=url_indice, session=session, timeout=timeout)
    if limite_documentos is not None:
        documentos = documentos[:limite_documentos]

    corpus: list[dict] = []
    errores: list[dict] = []

    for i, doc in enumerate(documentos, start=1):
        print(f"[{i}/{len(documentos)}] Extrayendo DDF: {doc['titulo'][:85]}")
        try:
            fragmentos = extraer_documento_ddf(
                url=doc["url"],
                titulo_documento=doc["titulo"],
                tipo_documento=doc["tipo_documento"],
                session=session,
                timeout=timeout,
            )
            if fragmentos:
                corpus.extend(fragmentos)
            else:
                errores.append({"url": doc["url"], "titulo": doc["titulo"], "motivo": "Sin fragmentos extraídos"})
        except Exception as exc:
            print(f"  [!] Error en {doc['url']}: {exc}")
            errores.append({"url": doc["url"], "titulo": doc["titulo"], "motivo": str(exc)})
        if pausa_segundos > 0:
            time.sleep(pausa_segundos)

    if not corpus:
        raise RuntimeError("No se pudo extraer ningún fragmento del DDF.")

    return corpus, errores


def obtener_corpus_ddf(
    modo: str = "estatico",
    archivo_backup: str = "corpus_ddf_v1.json",
    max_intentos: int = 3,
    limite_documentos: int | None = None,
    pausa_segundos: float = 0.4,
) -> dict | None:
    """Gestor Bronze del corpus DDF con interruptor `estatico` / `dinamico`."""
    settings = obtener_configuraciones()
    carpeta_salida = resolver_ruta(settings.paths.raw_corpus_dir)
    ruta_completa = os.path.join(carpeta_salida, archivo_backup)

    if modo == "estatico":
        print(f"[*] MODO ESTÁTICO: Cargando DDF desde '{ruta_completa}'...")
        if os.path.exists(ruta_completa):
            with open(ruta_completa, "r", encoding="utf-8") as f:
                return json.load(f)
        print(f"[!] Aviso: No se encontró '{ruta_completa}'. Ejecuta en modo 'dinamico' primero.")
        return None

    if modo == "dinamico":
        print("\n[*] MODO DINÁMICO: Extrayendo documentos del Dicasterio para la Doctrina de la Fe...")
        for intento in range(1, max_intentos + 1):
            try:
                corpus_fresco, errores = ejecutar_scraping_ddf(
                    limite_documentos=limite_documentos,
                    pausa_segundos=pausa_segundos,
                )
                os.makedirs(carpeta_salida, exist_ok=True)
                documento_maestro = {
                    "nivel_jerarquico": 2,
                    "tipo_corpus": "corpus_ddf",
                    "fuente": "Dicasterio para la Doctrina de la Fe",
                    "url_origen": INDEX_URL_DDF,
                    "fecha_generacion": datetime.now().strftime("%Y-%m-%d-%H:%M:%S"),
                    "total_numerales": len(corpus_fresco),
                    "total_errores": len(errores),
                    "errores_extraccion": errores,
                    "datos": corpus_fresco,
                }
                with open(ruta_completa, "w", encoding="utf-8") as f:
                    json.dump(documento_maestro, f, ensure_ascii=False, indent=4)

                print(
                    f"\n[+] ¡ÉXITO! DDF guardado en '{ruta_completa}' "
                    f"({len(corpus_fresco)} fragmentos, {len(errores)} avisos)."
                )
                return documento_maestro
            except Exception as exc:
                print(f"\n[!] Error en intento {intento}/{max_intentos}: {exc}")
                if intento < max_intentos:
                    time.sleep(5)
        return None

    print(f"[!] ERROR: Modo no reconocido '{modo}'. Utiliza 'estatico' o 'dinamico'.")
    return None


if __name__ == "__main__":
    resultado = obtener_corpus_ddf(modo="dinamico", archivo_backup="corpus_ddf_v1.json")
    if resultado:
        print(f"\n[+] Motor DDF finalizado: {resultado.get('total_numerales', 0)} fragmentos.")
