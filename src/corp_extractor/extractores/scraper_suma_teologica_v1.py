"""Scraper de la Suma Teológica de Santo Tomás de Aquino (obra completa: 5 partes).

Extrae las cuatro partes publicadas en HTML UTF-8 limpio desde hjg.com.ar/sumat/:
  - Parte I    (Prima):            https://hjg.com.ar/sumat/a/index.html (119 cuestiones)
  - Parte I-II (Prima Secundae):   https://hjg.com.ar/sumat/b/index.html (114 cuestiones)
  - Parte II-II(Secunda Secundae): https://hjg.com.ar/sumat/c/index.html (189 cuestiones)
  - Parte III  (Tertia):           https://hjg.com.ar/sumat/d/index.html (90 cuestiones)

Y completa el **Suplemento de la Tercera Parte** (*Supplementum Tertiae*, 99 cuestiones
sobre Penitencia, Unción de los enfermos, Orden sagrado, Matrimonio y Novísimos —
no incluido en `hjg.com.ar`) a partir de la edición española de dominio público
(Madrid, 1883, traducción de Hilario Abad de Aparicio, Tomo V en Internet Archive).

Decisión de diseño escolástico (anti-falsos positivos RAG):
Cada artículo de la Suma abre con *Objeciones* (posturas contrarias que Santo Tomás
refuta después). Para evitar que la búsqueda vectorial (ChromaDB) recupere una
objeción como si fuera doctrina afirmada por el autor:
  - `texto` (campo vectorizado) incluye únicamente:
    Título del artículo + *Respondo/Conclusión* + *Contra esto (Sed contra)* + *A las objeciones*.
  - `objeciones` conserva íntegras las objeciones como metadato separado en el JSON.

Guarda la salida en Zona Bronze (`data/corp_extractor/raw/corpus_suma_teologica_v1.json`).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

# Permitir ejecución tanto como módulo (`python -m ...`) como script directo.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import obtener_configuraciones, resolver_ruta

BASE_URL_SUMAT = "https://hjg.com.ar/sumat/"
URL_SUPLEMENTO_ARCHIVE = (
    "https://archive.org/download/"
    "idoc.pub_aquino-s-tomas-suma-teologica-suplemento/"
    "idoc.pub_aquino-s-tomas-suma-teologica-suplemento_djvu.txt"
)
USER_AGENT = "Mozilla/5.0 (compatible; VerificadorEclesialETL/1.0)"
DEFAULT_TIMEOUT = 30

PARTES_SUMA: tuple[tuple[str, str, str], ...] = (
    ("a", "I", "Parte I (Prima)"),
    ("b", "I-II", "Parte I-II (Prima Secundae)"),
    ("c", "II-II", "Parte II-II (Secunda Secundae)"),
    ("d", "III", "Parte III (Tertia)"),
)

TRATADOS_SUPLEMENTO: tuple[tuple[int, int, str], ...] = (
    (1, 28, "Los sacramentos > Penitencia (continuación)"),
    (29, 33, "Los sacramentos > Unción de los enfermos (Extremaunción)"),
    (34, 40, "Los sacramentos > Orden sagrado"),
    (41, 68, "Los sacramentos > Matrimonio"),
    (69, 99, "Escatología (Los Novísimos)"),
)

# Expresiones regulares para el texto de dominio público del Suplemento (Tomo V, 1883).
_RE_RUNNING_SUPL = re.compile(
    r"(?mi)^\s*(?:\d{1,3}\s+)?(?:CUESTI[ÓO0]N|CÜESTI[ÓO]N)\s+"
    r"([IVXLCYil1!|TÍ]+(?:\s+[IVXLCYil1!|TÍ]+)?)[\.,;:\s]*[—\-]+\s*ART[ÍI]CULO.*$"
)
_RE_Q_SUPL = re.compile(
    r"(?m)^\s*(?:CUESTI[ÓO0]N|CUESTION|CÜESTI[ÓO]N|QUESTI[ÓO]N)"
    r"(?:[ \t]*[\.\-:]?[ \t]*([IVXLCYil1!|TÍ]+(?:\s+[IVXLCYil1!|TÍ]+)?|PRIMERA))?"
    r"[\.,;:\s\)\(\d]*$",
    re.IGNORECASE,
)
_RE_ART_SUPL = re.compile(
    r"(?m)^\s*[AÁÄÅ][Rrnmbh]{0,3}T[ÍI1l]{1,2}\s*[CG]UL[O0][\s\.]*"
    r"([IVXLCYil1!|TÍh]+(?:\s+[IVXLCYil1!|TÍ]+)?|[ÚU]NIC[O0])"
    r"(?:[ \t]*[\.,;:\-—_~=]+[ \t]*)+(?=[¿?¡«“\"'A-ZÁÉÍÓÚÑa-z0-9])",
    re.IGNORECASE,
)
_RE_HEADER_PAG_SUPL = re.compile(
    r"(?mi)^\s*(?:[\]\d]{0,4}\s*)?(?:(?:AP[ÉE]NDICE\.\s*[—\-]+\s*)?CUESTI[ÓO0]N\s+.*?ART[ÍI]CULO.*|"
    r"SUMA\s+TEOL[ÓO]GICA\.\s*[—\-]+\s*TOMO\s+[VU].*|\d{1,3}\s*)$"
)
# Misma limpieza inline por si el OCR a dos columnas juntó la cabecera con un renglón del texto.
_RE_HEADER_INLINE_SUPL = re.compile(
    r"(?:SUMA\s+TEOL[ÓO]GICA\.\s*[—\-]+\s*TOMO\s+[VU][\.,]?|"
    r"(?:AP[ÉE]NDICE\.\s*[—\-]+\s*)?CUESTI[ÓO0]N\s+[IVXLCYil1!|TÍ]+[\.,]?\s*[—\-]+\s*ART[ÍI]CULOS?\s+[IVXLCYil1!|TÍ\s,y]+[\.,]?)",
    re.IGNORECASE,
)
_RE_SEDC_SUPL = re.compile(r"\bPor\s+el\s+contrario\b[,:\.]?", re.IGNORECASE)
_RE_CONCL_SUPL = re.compile(r"\b(?:Conclusi[óo]n|Responder[éeóo]mos|Respondo)\b[\.,:]?", re.IGNORECASE)
_RE_RESP_SUPL = re.compile(r"\bAl\s+(?:argumento\s+)?(?:1|primero)\b[\.\sº°2\?\"\*]*", re.IGNORECASE)
_RE_INICIO_OBJ_SUPL = re.compile(r"(?:\n|^)\s*1[\.\º°2\?\"\*]+\s*Parece\s+que\b", re.IGNORECASE)
_RE_OBJ_INLINE_SUPL = re.compile(r"\b1[\.\º°2\?\"\*]+\s*Parece\s+que\b", re.IGNORECASE)


def limpiar_espacios_puntuacion(texto: str) -> str:
    """Normaliza saltos de línea, espacios, comillas y puntuación tras extraer texto del DOM."""
    texto = texto.replace("\u00a0", " ").replace('"', "'")
    texto = re.sub(r"\s+", " ", texto)
    texto = re.sub(r"\s+([.,:;!?\)\]»”’])", r"\1", texto)
    texto = re.sub(r"([\({\[«“‘])\s+", r"\1", texto)
    return texto.strip()


def _texto_directo_li(nodo_li) -> str:
    """Extrae el rótulo de un nodo `<li>` de tratado sin descender a sub-listas `<ul>`/`<ol>`."""
    partes: list[str] = []
    for hijo in nodo_li.children:
        if getattr(hijo, "name", None) in ("ul", "ol"):
            continue
        if isinstance(hijo, str):
            partes.append(hijo)
        else:
            partes.append(hijo.get_text(separator=" "))
    limpio = limpiar_espacios_puntuacion(" ".join(partes))
    # Quitar viñetas decorativas (`•`, `-`) y rangos redundantes al inicio.
    limpio = re.sub(r"^[•\u2022\-–—\s]+", "", limpio).strip()
    return limpio


def parsear_indice_parte(
    html_indice: str,
    codigo_parte: str,
    sigla_parte: str,
    nombre_parte: str,
    base_url: str = BASE_URL_SUMAT,
) -> list[dict]:
    """Parsea `{parte}/index.html` y devuelve la lista ordenada de cuestiones con su tratado."""
    soup = BeautifulSoup(html_indice, "html.parser")
    url_parte = urljoin(base_url, f"{codigo_parte}/")
    raiz_lista = soup.find("ul", id="cuestiones") or soup

    cuestiones: list[dict] = []
    vistas: set[int] = set()

    for a in raiz_lista.find_all("a", href=True):
        href = a["href"].strip()
        m = re.match(r"^c(\d+)\.html$", href, re.IGNORECASE)
        if not m:
            continue
        num_cuestion = int(m.group(1))
        if num_cuestion in vistas:
            continue
        vistas.add(num_cuestion)

        titulo_cuestion = limpiar_espacios_puntuacion(a.get_text(separator=" "))
        # Quitar prefijo repetido "Cuestión 2:" si ya viene en el enlace
        titulo_limpio = re.sub(rf"^(?:cuesti[óo]n|c\.)\s*{num_cuestion}\s*[:.\-–]?\s*", "", titulo_cuestion, flags=re.IGNORECASE).strip()
        if not titulo_limpio:
            titulo_limpio = f"Cuestión {num_cuestion}"

        # Reconstruir jerarquía de tratados a partir de los <li> ancestros
        tratados: list[str] = []
        li_propio = a.find_parent("li")
        if li_propio is not None:
            for anc in reversed(li_propio.find_parents("li")):
                rotulo = _texto_directo_li(anc)
                if rotulo and rotulo not in tratados:
                    tratados.append(rotulo)

        cuestiones.append({
            "codigo_parte": codigo_parte,
            "sigla_parte": sigla_parte,
            "nombre_parte": nombre_parte,
            "tratado": " > ".join(tratados),
            "cuestion": num_cuestion,
            "titulo_cuestion": titulo_limpio,
            "url": urljoin(url_parte, href),
        })

    cuestiones.sort(key=lambda x: x["cuestion"])
    return cuestiones


def _limpiar_div_articulo(div) -> str:
    """Extrae texto limpio de un bloque de artículo eliminando botones auxiliares (`lat`)."""
    clon = BeautifulSoup(str(div), "html.parser")
    for span in clon.find_all("span", class_="lat"):
        span.decompose()
    for tag in clon.find_all(["script", "style"]):
        tag.decompose()
    return limpiar_espacios_puntuacion(clon.get_text(separator=" "))


def _unir_bloques(bloques: list[str]) -> str:
    """Une múltiples divs secuenciales (p. ej. varias objeciones o respuestas) de forma limpia."""
    partes = [b.strip() for b in bloques if b and b.strip()]
    return limpiar_espacios_puntuacion(" ".join(partes))


def parsear_cuestion_suma(
    html_cuestion: str,
    url: str,
    sigla_parte: str,
    nombre_parte: str,
    cuestion: int,
    titulo_cuestion: str = "",
    tratado: str = "",
) -> list[dict]:
    """Función pura de parseo HTML de una cuestión → lista de artículos (testeable sin red).

    Separa estrictamente las *Objeciones* (`class="ao"`) en el campo `objeciones`,
    dejando en `texto` la doctrina afirmada (*Sed contra* + *Respondo* + *A las objeciones*).
    """
    soup = BeautifulSoup(html_cuestion, "html.parser")

    # Si el título de la cuestión no vino del índice, leerlo del `<div class="qtit">`.
    if not titulo_cuestion:
        qtit = soup.find("div", class_="qtit")
        if qtit:
            titulo_cuestion = limpiar_espacios_puntuacion(qtit.get_text(separator=" "))

    partes_ctx = ["Suma Teológica", nombre_parte]
    if tratado:
        partes_ctx.append(tratado)
    etiqueta_q = f"Cuestión {cuestion}: {titulo_cuestion}" if titulo_cuestion else f"Cuestión {cuestion}"
    partes_ctx.append(etiqueta_q)
    contexto_cuestion = " > ".join(partes_ctx)

    articulos_extraidos: list[dict] = []
    for idx, div_art in enumerate(soup.find_all("div", class_="art"), start=1):
        art_id_attr = div_art.get("id") or f"a{idx}"
        m_num = re.search(r"(\d+)", art_id_attr)
        num_articulo = int(m_num.group(1)) if m_num else idx

        titulo_art = ""
        objeciones_bloques: list[str] = []
        sed_contra_bloques: list[str] = []
        respondo_bloques: list[str] = []
        respuestas_bloques: list[str] = []

        for bloque in div_art.find_all("div", recursive=False):
            clases = set(bloque.get("class") or [])
            texto_bloque = _limpiar_div_articulo(bloque)
            if not texto_bloque:
                continue

            if "atit" in clases:
                titulo_art = texto_bloque
            elif "ao" in clases:
                objeciones_bloques.append(texto_bloque)
            elif "asedc" in clases:
                sed_contra_bloques.append(texto_bloque)
            elif "aresp" in clases:
                respondo_bloques.append(texto_bloque)
            elif "aado" in clases:
                respuestas_bloques.append(texto_bloque)

        sed_contra = _unir_bloques(sed_contra_bloques)
        solucion = _unir_bloques(respondo_bloques)
        respuestas = _unir_bloques(respuestas_bloques)
        objeciones = _unir_bloques(objeciones_bloques)

        # Construir el texto doctrinal para vectorización RAG (sin las Objeciones refutadas).
        # Se coloca `Respondo` (Solución) inmediatamente tras el título del artículo para que
        # el núcleo doctrinal de Santo Tomás quede siempre dentro de la ventana inicial de tokens
        # del modelo de embeddings, seguido de `Contra esto` (Sed contra) y `A las objeciones`.
        partes_doctrina: list[str] = []
        if titulo_art:
            partes_doctrina.append(titulo_art if titulo_art.endswith((".", "?", "!")) else f"{titulo_art}.")
        if solucion:
            partes_doctrina.append(solucion)
        if sed_contra:
            partes_doctrina.append(sed_contra)
        if respuestas:
            partes_doctrina.append(respuestas)

        texto_doctrinal = limpiar_espacios_puntuacion(" ".join(partes_doctrina))
        if len(texto_doctrinal) < 25:
            continue

        contexto_articulo = f"{contexto_cuestion} > {titulo_art}" if titulo_art else f"{contexto_cuestion} > Artículo {num_articulo}"
        referencia_canonica = f"{sigla_parte}, q. {cuestion}, a. {num_articulo}"

        item: dict = {
            "numeral_id": referencia_canonica,
            "parte": sigla_parte,
            "cuestion": cuestion,
            "articulo": num_articulo,
            "contexto_jerarquico": contexto_articulo,
            "texto": texto_doctrinal,
            "url_origen": f"{url}#{art_id_attr}",
        }
        if objeciones:
            item["objeciones"] = objeciones
        if sed_contra:
            item["sed_contra"] = sed_contra
        if solucion:
            item["solucion"] = solucion
        if respuestas:
            item["respuestas_objeciones"] = respuestas

        articulos_extraidos.append(item)

    return articulos_extraidos


def obtener_mapa_cuestiones_suma(
    partes: tuple[tuple[str, str, str], ...] = PARTES_SUMA,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[dict]:
    """Descarga los índices de las partes seleccionadas y devuelve todas las cuestiones ordenadas."""
    print("[*] Analizando índices de la Suma Teológica en hjg.com.ar/sumat/...")
    cliente = session or requests.Session()
    todas: list[dict] = []

    for codigo, sigla, nombre in partes:
        url_idx = urljoin(BASE_URL_SUMAT, f"{codigo}/index.html")
        resp = cliente.get(url_idx, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code != 200:
            raise ConnectionError(f"Fallo HTTP {resp.status_code} en índice de Suma Teológica: {url_idx}")
        resp.encoding = "utf-8"
        cuestiones_parte = parsear_indice_parte(
            resp.text,
            codigo_parte=codigo,
            sigla_parte=sigla,
            nombre_parte=nombre,
            base_url=BASE_URL_SUMAT,
        )
        print(f"    - {nombre}: {len(cuestiones_parte)} cuestiones detectadas.")
        todas.extend(cuestiones_parte)

    print(f"[*] Total cuestiones de la Suma Teológica mapeadas: {len(todas)}.\n")
    return todas


def extraer_cuestion_suma(
    info_cuestion: dict,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[dict]:
    """Descarga y parsea una cuestión individual de la Suma Teológica."""
    cliente = session or requests.Session()
    resp = cliente.get(info_cuestion["url"], headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if resp.status_code != 200:
        raise ConnectionError(f"Fallo HTTP {resp.status_code} en: {info_cuestion['url']}")
    resp.encoding = "utf-8"
    return parsear_cuestion_suma(
        resp.text,
        url=info_cuestion["url"],
        sigla_parte=info_cuestion["sigla_parte"],
        nombre_parte=info_cuestion["nombre_parte"],
        cuestion=info_cuestion["cuestion"],
        titulo_cuestion=info_cuestion.get("titulo_cuestion", ""),
        tratado=info_cuestion.get("tratado", ""),
    )


def _tratado_suplemento(cuestion: int) -> str:
    """Devuelve el tratado canónico del Suplemento correspondiente a la cuestión `1..99`."""
    for ini, fin, nombre in TRATADOS_SUPLEMENTO:
        if ini <= cuestion <= fin:
            return nombre
    return "Suplemento"


def _romano_ocr_a_int(raw: str, max_val: int = 99) -> int | None:
    """Convierte numerales romanos de OCR del s. XIX (p. ej. `Il`, `LYI`, `XLVIIT`, `CXVIII`)."""
    # Reemplazar `l`/`i` minúsculas ANTES de `.upper()` para que `Il` sea `II` y no `IL` (49).
    s = (
        raw.strip()
        .replace("l", "I")
        .replace("i", "I")
        .replace("1", "I")
        .replace("!", "I")
        .replace("|", "I")
        .replace("]", "I")
        .replace("T", "I")
        .replace("t", "I")
        .replace("h", "I")
    )
    s = re.sub(r"\s+", "", s).upper()
    if s in ("PRIMERA", "UNICO", "ÚNICO", "UNIC0", "ÚNIC0"):
        return 1
    correcciones = {"CXVIII": "XCVIII", "LYI": "LVI", "VIÍ": "VII", "XLVIÍ": "XLVII"}
    s = correcciones.get(s, s).replace("Y", "V").replace("Í", "I")
    valores = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    if not s or any(c not in valores for c in s):
        return None
    total, prev = 0, 0
    for ch in reversed(s):
        v = valores[ch]
        total = total - v if v < prev else total + v
        prev = v
    return total if 1 <= total <= max_val else None


def _limpiar_texto_ocr_suplemento(bloque: str) -> str:
    """Limpia cabeceras de página, notas del editor de 1883, guiones de corte y comillas de margen."""
    bloque = _RE_HEADER_PAG_SUPL.sub("", bloque)
    # Quitar notas al pie del editor (`(1) ...`) sin cortar cabeceras estructurales del artículo.
    bloque = re.sub(
        r"(?m)^\(\d+\)\s+(?:(?!(?:\n\n|ART[ÍI]CULO|Conclusi[óo]n|Por el contrario|Responder|Al\s)).*(?:\n|$))+",
        "\n",
        bloque,
    )
    # Unir palabras partidas con guion al final de línea
    bloque = re.sub(r"([A-Za-zÁÉÍÓÚáéíóúÑñ])-\s*\n+\s*([a-záéíóúñ])", r"\1\2", bloque)
    # Quitar comillas de margen repetidas (`» `) propias de la tipografía del siglo XIX
    bloque = re.sub(r"(?m)^\s*»\s*", "", bloque)
    limpio = limpiar_espacios_puntuacion(bloque)
    # Quitar también cabeceras que quedaron pegadas en línea por OCR a dos columnas.
    limpio = _RE_HEADER_INLINE_SUPL.sub(" ", limpio)
    return limpiar_espacios_puntuacion(limpio)


def _dividir_articulos_fusionados(raw_art: str) -> list[str]:
    """Si un encabezado `ARTÍCULO` muy dañado por OCR no se detectó y fusionó dos artículos,
    divide el bloque justo antes del inicio del segundo artículo (`1.º Parece que...`)."""
    # Buscar si después de la primera `Conclusion.` aparece un bloque nuevo `1.º Parece que`
    # seguido por otra `Conclusion.` — señal inequívoca de un segundo artículo pegado.
    m_c1 = _RE_CONCL_SUPL.search(raw_art)
    if not m_c1:
        return [raw_art]

    segmentos: list[str] = []
    inicio_seg = 0
    cursor = m_c1.end()

    while True:
        m_obj_next = _RE_INICIO_OBJ_SUPL.search(raw_art, cursor)
        if not m_obj_next:
            break
        m_c_next = _RE_CONCL_SUPL.search(raw_art, m_obj_next.end())
        if not m_c_next:
            break
        # Retroceder hasta una línea breve previa (el título OCR dañado del segundo artículo) si existe.
        corte = m_obj_next.start()
        ventana_prev = raw_art[max(inicio_seg, corte - 220):corte]
        m_tit_ocr = re.search(r"(?m)\n\n([^\n]{10,180}\?\s*(?:\(\d+\))?)\s*$", ventana_prev)
        if m_tit_ocr:
            corte = max(inicio_seg, corte - 220) + m_tit_ocr.start() + 2
        if corte > inicio_seg + 150:
            segmentos.append(raw_art[inicio_seg:corte])
            inicio_seg = corte
        cursor = m_c_next.end()

    segmentos.append(raw_art[inicio_seg:])
    return segmentos


def parsear_suplemento_texto(
    texto_crudo: str,
    url_origen: str = URL_SUPLEMENTO_ARCHIVE,
) -> list[dict]:
    """Función pura que parsea el texto completo del Suplemento (99 cuestiones, 1883) sin red.

    Aplica la misma regla escolástica anti-falsos positivos que en las Partes I–III:
    `texto` contiene Título + Conclusión/Responderemos + Por el contrario + Respuestas,
    aislando las *Objeciones* en el campo metadato `objeciones`.
    """
    # 1. Aislamiento del cuerpo principal (desde CUESTIÓN PRIMERA hasta antes de APÉNDICE/DICCIONARIO)
    m_ini = re.search(r"(?m)^\s*CUESTI[ÓO]N\s+(?:PRIMERA|I)\b", texto_crudo, re.IGNORECASE)
    inicio = m_ini.start() if m_ini else 0
    busqueda_fin_desde = max(inicio, int(len(texto_crudo) * 0.65))
    m_fin = re.search(r"(?m)^\s*(?:AP[ÉE]NDICE|DICCIONARIO)\b", texto_crudo[busqueda_fin_desde:])
    fin_cuerpo = (busqueda_fin_desde + m_fin.start()) if m_fin else len(texto_crudo)
    cuerpo = texto_crudo[inicio:fin_cuerpo]

    # 2. Localizar cabeceras de cuestión en orden secuencial 1..99, validando contra running headers
    cands: list[tuple[int, int, int | None, int | None]] = []
    for m in _RE_Q_SUPL.finditer(cuerpo):
        ln = m.group(0)
        if "ART" in ln.upper() or "—" in ln or "TOMO" in ln.upper():
            continue
        raw_num = m.group(1) or ""
        num = _romano_ocr_a_int(raw_num, max_val=99) if raw_num else None
        m_run = _RE_RUNNING_SUPL.search(cuerpo, m.end(), min(len(cuerpo), m.end() + 8500))
        run_num = _romano_ocr_a_int(m_run.group(1), max_val=99) if m_run else None
        cands.append((m.start(), m.end(), num, run_num))

    cuestiones_pos: list[tuple[int, int, int]] = []
    ultimo = 0
    for st, en, num, run_num in cands:
        esperado = ultimo + 1
        elegido: int | None = None
        if num == esperado:
            elegido = num
        elif run_num == esperado:
            elegido = run_num
        elif num is not None and esperado < num <= esperado + 2 and (run_num is None or run_num == num):
            elegido = num
        if elegido is not None:
            cuestiones_pos.append((elegido, st, en))
            ultimo = elegido

    if not cuestiones_pos:
        return []

    # 3. Extraer los artículos de cada cuestión
    articulos_supl: list[dict] = []
    nombre_parte = "Suplemento de la Tercera Parte (Supplementum)"

    for idx_q, (qnum, _st, en) in enumerate(cuestiones_pos):
        q_fin = cuestiones_pos[idx_q + 1][1] if (idx_q + 1) < len(cuestiones_pos) else len(cuerpo)
        bloque_q = cuerpo[en:q_fin]

        art_matches = [
            m for m in _RE_ART_SUPL.finditer(bloque_q)
            if "CUESTI" not in bloque_q[max(0, m.start() - 40): m.start()].upper()
            and not re.match(r"^[\d\s]+$", bloque_q[m.end(): m.end() + 20])
        ]

        intro = bloque_q[: art_matches[0].start()] if art_matches else bloque_q[:300]
        lineas_intro = [
            ln.strip() for ln in intro.splitlines()
            if ln.strip() and not re.match(r"^\d{1,3}$", ln.strip())
        ]
        titulo_cuestion = _limpiar_texto_ocr_suplemento(lineas_intro[0]) if lineas_intro else f"Cuestión {qnum}"
        tratado = _tratado_suplemento(qnum)
        contexto_cuestion = f"Suma Teológica > {nombre_parte} > {tratado} > Cuestión {qnum}: {titulo_cuestion}"

        sub_articulos_crudos: list[tuple[str, str]] = []
        for idx_a, am in enumerate(art_matches, start=1):
            a_fin = art_matches[idx_a].start() if idx_a < len(art_matches) else len(bloque_q)
            raw_bloque = bloque_q[am.start():a_fin]
            for sub_raw in _dividir_articulos_fusionados(raw_bloque):
                sub_articulos_crudos.append((am.group(1), sub_raw))

        num_emitido = 0
        for _raw_rom, raw_art in sub_articulos_crudos:
            # Separar título del artículo (hasta `?`, o antes de `1.º Parece que`, o doble salto)
            m_obj_ini = _RE_INICIO_OBJ_SUPL.search(raw_art[:500])
            m_qmark = re.search(r"\?(?:\s*\(\d+\))?", raw_art[:420])
            if m_qmark and (m_obj_ini is None or m_qmark.end() <= m_obj_ini.start() + 10):
                titulo_art = _limpiar_texto_ocr_suplemento(raw_art[: m_qmark.end()])
                resto_crudo = raw_art[m_qmark.end():]
            elif m_obj_ini:
                titulo_art = _limpiar_texto_ocr_suplemento(raw_art[: m_obj_ini.start()])
                resto_crudo = raw_art[m_obj_ini.start():]
            else:
                partes_tit = raw_art.split("\n\n", 1)
                titulo_art = _limpiar_texto_ocr_suplemento(partes_tit[0])
                resto_crudo = partes_tit[1] if len(partes_tit) > 1 else ""

            resto = _limpiar_texto_ocr_suplemento(resto_crudo)
            if not resto:
                continue

            m_c = _RE_CONCL_SUPL.search(resto)
            m_s = _RE_SEDC_SUPL.search(resto)

            objeciones, sed_contra, solucion, respuestas = "", "", "", ""
            if m_c:
                if m_s and m_s.start() < m_c.start():
                    objeciones = resto[: m_s.start()].strip()
                    sed_contra = resto[m_s.start(): m_c.start()].strip()
                else:
                    objeciones = resto[: m_c.start()].strip()
                desde_sol = resto[m_c.start():].strip()
                m_r = _RE_RESP_SUPL.search(desde_sol)
                if m_r:
                    solucion = desde_sol[: m_r.start()].strip()
                    respuestas = desde_sol[m_r.start():].strip()
                else:
                    solucion = desde_sol
            else:
                solucion = resto

            # Cinturón de seguridad: si aún quedara un `1.º Parece que` residual al final de
            # `solucion` o `respuestas` (p. ej. objeción huérfana sin `Conclusion.`), moverlo a `objeciones`.
            for campo_nombre in ("solucion", "respuestas"):
                val = solucion if campo_nombre == "solucion" else respuestas
                m_fuga = _RE_OBJ_INLINE_SUPL.search(val)
                if m_fuga:
                    fuga_txt = val[m_fuga.start():].strip()
                    val_limpio = val[: m_fuga.start()].strip()
                    objeciones = limpiar_espacios_puntuacion(f"{objeciones} {fuga_txt}") if objeciones else fuga_txt
                    if campo_nombre == "solucion":
                        solucion = val_limpio
                    else:
                        respuestas = val_limpio

            # Núcleo doctrinal primero: Título → Conclusión/Responderemos → Por el contrario → Respuestas
            partes_doctrina: list[str] = []
            if titulo_art:
                partes_doctrina.append(titulo_art if titulo_art.endswith((".", "?", "!")) else f"{titulo_art}.")
            if solucion:
                partes_doctrina.append(solucion)
            if sed_contra:
                partes_doctrina.append(sed_contra)
            if respuestas:
                partes_doctrina.append(respuestas)

            texto_doctrinal = limpiar_espacios_puntuacion(" ".join(partes_doctrina))
            # Descartar fragmentos falsos (<200 chars, p. ej. una referencia cruzada `ARTÍCULO II` en una nota).
            if len(texto_doctrinal) < 200:
                continue

            num_emitido += 1
            num_art = num_emitido

            item: dict = {
                "numeral_id": f"Supl., q. {qnum}, a. {num_art}",
                "parte": "Supl.",
                "cuestion": qnum,
                "articulo": num_art,
                "contexto_jerarquico": f"{contexto_cuestion} > {titulo_art or f'Artículo {num_art}'}",
                "texto": texto_doctrinal,
                "url_origen": url_origen,
            }
            if objeciones:
                item["objeciones"] = objeciones
            if sed_contra:
                item["sed_contra"] = sed_contra
            if solucion:
                item["solucion"] = solucion
            if respuestas:
                item["respuestas_objeciones"] = respuestas
            articulos_supl.append(item)

    return articulos_supl


def extraer_suplemento_suma(
    url_texto: str = URL_SUPLEMENTO_ARCHIVE,
    session: requests.Session | None = None,
    timeout: int = 60,
) -> list[dict]:
    """Descarga y parsea el Suplemento de la Tercera Parte (99 cuestiones, dominio público 1883)."""
    print("[*] Descargando Suplemento de la Tercera Parte (edición dominio público 1883, archive.org)...")
    cliente = session or requests.Session()
    resp = cliente.get(url_texto, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if resp.status_code != 200:
        raise ConnectionError(f"Fallo HTTP {resp.status_code} al descargar Suplemento: {url_texto}")
    texto = resp.content.decode("utf-8", errors="replace")
    articulos = parsear_suplemento_texto(texto, url_origen=url_texto)
    print(f"    - Suplemento (Supplementum): {len(articulos)} artículos extraídos (99 cuestiones).\n")
    return articulos


def ejecutar_scraping_suma_teologica(
    partes: tuple[tuple[str, str, str], ...] = PARTES_SUMA,
    limite_cuestiones: int | None = None,
    pausa_segundos: float = 0.25,
    timeout: int = DEFAULT_TIMEOUT,
    incluir_suplemento: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Ejecuta el scraping completo (o acotado) de la Suma Teológica (Partes I–III + Suplemento)."""
    session = requests.Session()
    cuestiones = obtener_mapa_cuestiones_suma(partes=partes, session=session, timeout=timeout)
    if limite_cuestiones is not None:
        cuestiones = cuestiones[:limite_cuestiones]

    corpus: list[dict] = []
    errores: list[dict] = []

    for i, info in enumerate(cuestiones, start=1):
        print(f"[{i}/{len(cuestiones)}] Extrayendo Suma {info['sigla_parte']} q.{info['cuestion']}: {info['titulo_cuestion'][:70]}")
        try:
            articulos = extraer_cuestion_suma(info, session=session, timeout=timeout)
            if articulos:
                corpus.extend(articulos)
            else:
                errores.append({"url": info["url"], "motivo": "Sin artículos extraídos"})
        except Exception as exc:
            print(f"  [!] Error en {info['url']}: {exc}")
            errores.append({"url": info["url"], "motivo": str(exc)})
        if pausa_segundos > 0:
            time.sleep(pausa_segundos)

    # Completar con el Suplemento de la Tercera Parte (99 cuestiones) salvo ejecución acotada de prueba.
    if incluir_suplemento and limite_cuestiones is None:
        try:
            articulos_supl = extraer_suplemento_suma(session=session, timeout=max(timeout, 60))
            if articulos_supl:
                corpus.extend(articulos_supl)
            else:
                errores.append({"url": URL_SUPLEMENTO_ARCHIVE, "motivo": "Suplemento sin artículos extraídos"})
        except Exception as exc:
            print(f"  [!] Error al extraer Suplemento: {exc}")
            errores.append({"url": URL_SUPLEMENTO_ARCHIVE, "motivo": str(exc)})

    if not corpus:
        raise RuntimeError("No se pudo extraer ningún artículo de la Suma Teológica.")

    return corpus, errores


def obtener_corpus_suma_teologica(
    modo: str = "estatico",
    archivo_backup: str = "corpus_suma_teologica_v1.json",
    max_intentos: int = 3,
    limite_cuestiones: int | None = None,
    pausa_segundos: float = 0.25,
    incluir_suplemento: bool = True,
) -> dict | None:
    """Gestor Bronze del corpus de la Suma Teológica con interruptor `estatico` / `dinamico`."""
    settings = obtener_configuraciones()
    carpeta_salida = resolver_ruta(settings.paths.raw_corpus_dir)
    ruta_completa = os.path.join(carpeta_salida, archivo_backup)

    if modo == "estatico":
        print(f"[*] MODO ESTÁTICO: Cargando Suma Teológica desde '{ruta_completa}'...")
        if os.path.exists(ruta_completa):
            with open(ruta_completa, "r", encoding="utf-8") as f:
                return json.load(f)
        print(f"[!] Aviso: No se encontró '{ruta_completa}'. Ejecuta en modo 'dinamico' primero.")
        return None

    if modo == "dinamico":
        print("\n[*] MODO DINÁMICO: Extrayendo Suma Teológica (Partes I–III + Suplemento)...")
        for intento in range(1, max_intentos + 1):
            try:
                corpus_fresco, errores = ejecutar_scraping_suma_teologica(
                    limite_cuestiones=limite_cuestiones,
                    pausa_segundos=pausa_segundos,
                    incluir_suplemento=incluir_suplemento,
                )
                os.makedirs(carpeta_salida, exist_ok=True)
                documento_maestro = {
                    "nivel_jerarquico": 2,
                    "tipo_corpus": "corpus_suma_teologica",
                    "fuente": "Suma Teológica - Santo Tomás de Aquino",
                    "url_origen": BASE_URL_SUMAT,
                    "fecha_generacion": datetime.now().strftime("%Y-%m-%d-%H:%M:%S"),
                    "total_numerales": len(corpus_fresco),
                    "total_errores": len(errores),
                    "errores_extraccion": errores,
                    "datos": corpus_fresco,
                }
                with open(ruta_completa, "w", encoding="utf-8") as f:
                    json.dump(documento_maestro, f, ensure_ascii=False, indent=4)

                print(
                    f"\n[+] ¡ÉXITO! Suma Teológica guardada en '{ruta_completa}' "
                    f"({len(corpus_fresco)} artículos, {len(errores)} avisos)."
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
    resultado = obtener_corpus_suma_teologica(modo="dinamico", archivo_backup="corpus_suma_teologica_v1.json")
    if resultado:
        print(f"\n[+] Motor Suma Teológica finalizado: {resultado.get('total_numerales', 0)} artículos.")
