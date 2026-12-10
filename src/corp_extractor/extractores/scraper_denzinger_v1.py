"""Scraper del Denzinger (Enchiridion Symbolorum) desde Biblia Clerus (clerus.org).

Extrae el Manual de los Símbolos, Definiciones y Declaraciones de la Iglesia en
materia de Fe y Costumbres (traducción española de Daniel Ruiz Bueno), partiendo de:
    https://www.clerus.org/bibliaclerusonline/es/fe3.htm
y su sumario oficial (`p0.htm`), cubriendo las 49 páginas en español (`fe3.htm`..`fgn.htm`).

Preserva la doble numeración canónica:
  - `numeral_id` / `ds_id`: numeración Denzinger-Schönmetzer (DS, p. ej. 3021, 3900)
  - `dz_id`: numeración Denzinger clásica cuando figura en el texto (p. ej. 1801, 2331)

Guarda la salida en Zona Bronze (`data/corp_extractor/raw/corpus_denzinger_v1.json`).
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

BASE_URL_CLERUS = "https://www.clerus.org/bibliaclerusonline/es/"
START_URL_DENZINGER = urljoin(BASE_URL_CLERUS, "fe3.htm")
INDEX_URL_DENZINGER = urljoin(BASE_URL_CLERUS, "p0.htm")
USER_AGENT = "Mozilla/5.0 (compatible; VerificadorEclesialETL/1.0)"
DEFAULT_TIMEOUT = 30

# Marcadores estructurales del HTML generado por Ictus 3 en clerus.org:
# - Encabezados: <a Name=...><h2><a href=p0.htm#...>Título</a></h2>
# - Numerales DS: <a name=a11><b>1</b> ... (opcionalmente seguido de <b>Dz</b> 1)
_RE_EVENTO_HTML = re.compile(
    r"(?P<h2_bloque><h2\b[^>]*>.*?</h2>)"
    r"|(?P<ds_bloque><a\s+name\s*=\s*['\"]?(?P<anchor>[a-z0-9]+)['\"]?\s*>\s*<b>\s*(?P<ds>\d+[a-z]?)\s*</b>)",
    re.IGNORECASE | re.DOTALL,
)
_RE_DZ_INICIO = re.compile(r"^\s*<b>\s*Dz\s*</b>\s*(\d+[a-z]?)\b", re.IGNORECASE)
_RE_DZ_INLINE = re.compile(r"<b>\s*Dz\s*</b>\s*(\d+[a-z]?)\b", re.IGNORECASE)
_RE_TITULO_LIBRO = re.compile(
    r"^MANUAL\s+DE\s+LOS\s+S[ÍI]MBOLOS,\s+DEFINICIONES\s+Y\s+DECLARACIONES",
    re.IGNORECASE,
)
# Listados de errores o proposiciones condenadas en el Denzinger (Wicleff, Lutero, Quesnel, Syllabus, etc.).
# Se excluyen textos positivos o profesiones de fe ortodoxas que contienen la palabra "errores"
# ("Juramento contra los errores del modernismo", "De los errores de los armenios/adopcianos", etc.).
_RE_EXCLUSION_CONDENADA = re.compile(
    r"\b(?:juramento\s+contra\s+los\s+errores|de\s+los\s+errores\s+de|acerca\s+de\s+algunos\s+errores|"
    r"de\s+las\s+falsas\s+doctrinas|de\s+algunas\s+falsas\s+opiniones)\b",
    re.IGNORECASE,
)
_RE_PROPOSICION_CONDENADA = re.compile(
    r"(?:^|>\s*|-\s*|§\s*[IVX]+\.\s*)(?:\[[^\]]+\]\s*)?"
    r"(?:errores\s+(?:de|varios|filos[óo]ficos|acerca|sobre|relativos|del|de\s+los|condenados)|"
    r"error\s+(?:acerca|sobre)|proposici[óo]n\s+err[óo]nea|proposiciones\s+condenadas|syllabus\b)"
    r"|PIO\s+IX.*§\s*(?:I|II|III|IV)\.\s*(?:Pante[íi]smo|Racionalismo|Indiferentismo|Socialismo)",
    re.IGNORECASE,
)


def es_contexto_proposicion_condenada(contexto: str) -> bool:
    """Determina con alta precisión si un encabezado del Denzinger lista errores condenados."""
    if _RE_EXCLUSION_CONDENADA.search(contexto):
        return False
    return bool(_RE_PROPOSICION_CONDENADA.search(contexto))


def decodificar_html_clerus(contenido: bytes) -> str:
    """Decodifica páginas de clerus.org (declaradas ISO-8859-1 / Windows-1252)."""
    try:
        return contenido.decode("utf-8")
    except UnicodeDecodeError:
        return contenido.decode("cp1252", errors="replace")


def limpiar_texto_denzinger(texto: str) -> str:
    """Normaliza espacios, puntuación y marcas editoriales propias de Ictus (`£[`)."""
    texto = texto.replace("\u00a0", " ")
    # Ictus codifica corchetes editoriales como `£[...]`
    texto = texto.replace("£[", "[").replace("£", "")
    texto = texto.replace('"', "'")
    texto = re.sub(r"\s+", " ", texto)
    # Quitar espacios antes de signos de cierre y después de apertura
    texto = re.sub(r"\s+([.,:;!?\)\]»”’])", r"\1", texto)
    texto = re.sub(r"([\({\[«“‘])\s+", r"\1", texto)
    return texto.strip()


def _limpiar_encabezado(html_h2: str) -> str:
    """Extrae texto limpio de un <h2> de Denzinger eliminando llamadas `(1)` finales."""
    soup = BeautifulSoup(html_h2, "html.parser")
    txt = limpiar_texto_denzinger(soup.get_text(separator=" "))
    # Quitar número de nota bibliográfica al final del título: ej. "SIMBOLO APOSTOLICO (1)"
    txt = re.sub(r"\s*\(\d+\)\s*$", "", txt).strip()
    return txt


def _es_encabezado_mayor(titulo: str) -> bool:
    """Distingue encabezados de primer nivel (Concilios, Papas, Símbolos en MAYÚSCULAS)."""
    letras = [c for c in titulo if c.isalpha()]
    if len(letras) < 4:
        return False
    mayus = sum(1 for c in letras if c.isupper())
    return (mayus / len(letras)) >= 0.75


def _normalizar_numeral_id(ds_str: str) -> int | str:
    """Convierte el identificador DS a entero cuando es puramente numérico."""
    limpio = ds_str.strip()
    return int(limpio) if limpio.isdigit() else limpio


def parsear_sumario_denzinger(html_sumario: str, base_url: str = BASE_URL_CLERUS) -> list[str]:
    """Extrae la lista ordenada y deduplicada de URLs de páginas en español desde `p0.htm`."""
    soup = BeautifulSoup(html_sumario, "html.parser")
    paginas: list[str] = []
    vistas: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        pagina = href.split("#")[0]
        # Las páginas del Denzinger en español siguen el patrón `fe*.htm`, `ff*.htm`, `fg*.htm`.
        # Se excluye `pz.htm` (versión en latín) e índices auxiliares.
        if not re.match(r"^f[a-z0-9]{2,3}\.htm$", pagina, re.IGNORECASE):
            continue
        url_completa = urljoin(base_url, pagina)
        if url_completa not in vistas:
            vistas.add(url_completa)
            paginas.append(url_completa)

    return paginas


def obtener_siguiente_pagina(html_pagina: str, base_url: str = BASE_URL_CLERUS) -> str | None:
    """Detecta el enlace `<a href=...><img title=Siguiente src=s.gif></a>` para recorrido encadenado."""
    soup = BeautifulSoup(html_pagina, "html.parser")
    for img in soup.find_all("img"):
        titulo = (img.get("title") or "").lower()
        src = (img.get("src") or "").lower()
        if "siguiente" in titulo or src.endswith("s.gif"):
            enlace = img.find_parent("a", href=True)
            if enlace:
                pagina = enlace["href"].strip().split("#")[0]
                if re.match(r"^f[a-z0-9]{2,3}\.htm$", pagina, re.IGNORECASE):
                    return urljoin(base_url, pagina)
    return None


def _actualizar_estado_contexto(estado: dict[str, str], titulo_h2: str) -> None:
    """Actualiza el contexto jerárquico acumulado (sección mayor + subsección)."""
    if not titulo_h2 or _RE_TITULO_LIBRO.match(titulo_h2):
        return
    if _es_encabezado_mayor(titulo_h2):
        # Conservar el último gran bloque (p. ej. "SIMBOLOS" o el Papa/Concilio actual)
        if titulo_h2.upper() in {"SIMBOLOS", "SÍMBOLOS", "DOCUMENTOS DE LOS ROMANOS PONTIFICES Y DE LOS CONCILIOS"}:
            estado["bloque"] = titulo_h2
            estado["documento"] = ""
            estado["subseccion"] = ""
        else:
            estado["documento"] = titulo_h2
            estado["subseccion"] = ""
    else:
        estado["subseccion"] = titulo_h2


def _construir_contexto(estado: dict[str, str]) -> str:
    """Arma la cadena `contexto_jerarquico` con el formato `A > B > C` del proyecto."""
    partes = ["Denzinger"]
    for clave in ("bloque", "documento", "subseccion"):
        val = estado.get(clave, "").strip()
        if val and val not in partes:
            partes.append(val)
    return " > ".join(partes)


def _limpiar_html_cuerpo_numeral(fragmento_html: str) -> tuple[str, list[str]]:
    """Extrae el texto limpio de un numeral DS y la lista de números Dz asociados."""
    # Cortar iconos finales de navegación/pie (`<hr>`, enlaces a versión latina `LA.gif`, `s.gif`, `i.gif`)
    fragmento_html = re.split(r"<hr\b", fragmento_html, maxsplit=1, flags=re.IGNORECASE)[0]

    dz_ids: list[str] = []
    # Si comienza con `<b>Dz</b> NNN`, extraer y quitar ese prefijo del texto doctrinal.
    m_ini = _RE_DZ_INICIO.match(fragmento_html)
    if m_ini:
        dz_ids.append(m_ini.group(1))
        fragmento_html = fragmento_html[m_ini.end():]

    # Detectar también marcas `<b>Dz</b> NNN` intercaladas en el cuerpo (p. ej. Dz 2332 en DS 3901).
    for m_in in _RE_DZ_INLINE.finditer(fragmento_html):
        if m_in.group(1) not in dz_ids:
            dz_ids.append(m_in.group(1))
    fragmento_html = _RE_DZ_INLINE.sub(" ", fragmento_html)

    # Normalizar saltos de línea del código fuente y saltos `<br>` en espacios limpios.
    fragmento_html = re.sub(r"[\r\n\t]+", " ", fragmento_html)
    fragmento_html = re.sub(r"<br\s*/?>", " ", fragmento_html, flags=re.IGNORECASE)

    soup = BeautifulSoup(fragmento_html, "html.parser")
    for tag in soup.find_all(["script", "style", "img"]):
        tag.decompose()
    # Quitar enlaces de navegación que ya quedaron vacíos tras descomponer `<img>` (`LA.gif`, `c.gif`).
    for a in list(soup.find_all("a")):
        if not a.get_text(strip=True):
            a.decompose()

    texto = limpiar_texto_denzinger(soup.get_text(separator=" "))
    # Limpiar dos puntos o punto y coma huérfanos inmediatamente tras `<b>Dz</b> N:`
    texto = re.sub(r"^[:;]+\s*", "", texto).strip()
    return texto, dz_ids


def _subdividir_multi_dz(fragmento_html: str) -> list[tuple[str, str | None]]:
    """Si un único bloque DS muy extenso agrupa varios `<b>Dz</b>`, los separa por cada Dz.

    Ejemplo: `DS 3500` (*Pascendi*) contiene 8 secciones (`Dz 2102`..`2109`, 16,7 KB).
    Separarlas por su marcador canónico `<b>Dz</b>` evita truncamiento en embeddings sin
    perder ni alterar una sola palabra del texto original.
    """
    cuerpo = re.split(r"<hr\b", fragmento_html, maxsplit=1, flags=re.IGNORECASE)[0]
    coincidencias = list(_RE_DZ_INLINE.finditer(cuerpo))
    if len(coincidencias) < 2 or len(cuerpo) <= 2400:
        texto, dz_ids = _limpiar_html_cuerpo_numeral(fragmento_html)
        dz_str = dz_ids[0] if len(dz_ids) == 1 else (", ".join(dz_ids) if dz_ids else None)
        return [(texto, dz_str)] if texto else []

    partes: list[tuple[str, str | None]] = []
    # Texto introductorio previo al primer `<b>Dz</b>` (si tiene entidad suficiente).
    prefijo_html = cuerpo[: coincidencias[0].start()]
    prefijo_txt, _ = _limpiar_html_cuerpo_numeral(prefijo_html)
    if len(prefijo_txt) >= 35:
        partes.append((prefijo_txt, None))

    for idx, m in enumerate(coincidencias):
        dz_num = m.group(1)
        ini = m.end()
        fin = coincidencias[idx + 1].start() if (idx + 1) < len(coincidencias) else len(cuerpo)
        sub_txt, _ = _limpiar_html_cuerpo_numeral(cuerpo[ini:fin])
        if len(sub_txt) >= 15:
            partes.append((sub_txt, dz_num))
    return partes


def parsear_pagina_denzinger(
    html_crudo: str,
    url_pagina: str,
    estado_contexto: dict[str, str] | None = None,
) -> list[dict]:
    """Función pura de parseo HTML de una página del Denzinger (testeable sin red).

    `estado_contexto` puede pasarse de una página a la siguiente para heredar el
    Concilio o Pontífice vigente cuando un documento cruza varias páginas HTML.
    """
    estado = estado_contexto if estado_contexto is not None else {"bloque": "", "documento": "", "subseccion": ""}

    # Aislamos desde el primer `<hr>` (fin de la barra de navegación superior de clerus.org).
    match_hr = re.search(r"<hr\b[^>]*>", html_crudo, re.IGNORECASE)
    cuerpo = html_crudo[match_hr.end():] if match_hr else html_crudo

    eventos = list(_RE_EVENTO_HTML.finditer(cuerpo))
    if not eventos:
        return []

    fragmentos: list[dict] = []
    for idx, ev in enumerate(eventos):
        fin_contenido = eventos[idx + 1].start() if (idx + 1) < len(eventos) else len(cuerpo)

        if ev.group("h2_bloque"):
            titulo = _limpiar_encabezado(ev.group("h2_bloque"))
            _actualizar_estado_contexto(estado, titulo)
            # Rescatar bloques `<b>Dz</b> NNN` que aparecen tras un <h2> sin ancla `<b>DS</b>` previa
            # (p. ej. Dz 3, 6, 9, 15, 17, 162, 173, 350..353 en clerus.org).
            hueco_html = cuerpo[ev.end():fin_contenido]
            dz_sueltos = list(_RE_DZ_INLINE.finditer(hueco_html))
            if dz_sueltos:
                contexto = _construir_contexto(estado)
                es_condenada = es_contexto_proposicion_condenada(contexto)
                etiqueta_cond = estado.get("subseccion") or estado.get("documento") or "Magisterio"
                for dz_idx, m_dz in enumerate(dz_sueltos):
                    dz_num = m_dz.group(1)
                    ini_dz = m_dz.end()
                    fin_dz = dz_sueltos[dz_idx + 1].start() if (dz_idx + 1) < len(dz_sueltos) else len(hueco_html)
                    txt_dz, _ = _limpiar_html_cuerpo_numeral(hueco_html[ini_dz:fin_dz])
                    if len(txt_dz) < 15:
                        continue
                    texto_final = (
                        f"[Proposición condenada — {etiqueta_cond}] {txt_dz}"
                        if es_condenada
                        else txt_dz
                    )
                    fragmentos.append({
                        "numeral_id": f"Dz {dz_num}",
                        "ds_id": "",
                        "dz_id": dz_num,
                        "contexto_jerarquico": contexto,
                        "texto": texto_final,
                        "es_proposicion_condenada": es_condenada,
                        "url_origen": url_pagina,
                    })
            continue

        ds_str = ev.group("ds")
        anchor = ev.group("anchor")
        inicio_contenido = ev.end()
        fragmento_html = cuerpo[inicio_contenido:fin_contenido]

        contexto = _construir_contexto(estado)
        es_condenada = es_contexto_proposicion_condenada(contexto)
        etiqueta_cond = estado.get("subseccion") or estado.get("documento") or "Magisterio"

        subpartes = _subdividir_multi_dz(fragmento_html)
        es_multi = len(subpartes) > 1

        for sub_idx, (texto_limpio, dz_valor) in enumerate(subpartes, start=1):
            if len(texto_limpio) < 15:
                continue
            texto_final = (
                f"[Proposición condenada — {etiqueta_cond}] {texto_limpio}"
                if es_condenada
                else texto_limpio
            )
            if es_multi:
                numeral_id: int | str = f"{ds_str} (Dz {dz_valor})" if dz_valor else f"{ds_str}.{sub_idx}"
            else:
                numeral_id = _normalizar_numeral_id(ds_str)

            item: dict = {
                "numeral_id": numeral_id,
                "ds_id": ds_str,
                "contexto_jerarquico": contexto,
                "texto": texto_final,
                "es_proposicion_condenada": es_condenada,
                "url_origen": f"{url_pagina}#{anchor}",
            }
            if dz_valor:
                item["dz_id"] = dz_valor
            fragmentos.append(item)

    return fragmentos


def obtener_paginas_denzinger(
    url_sumario: str = INDEX_URL_DENZINGER,
    url_inicio: str = START_URL_DENZINGER,
    session: requests.Session | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[str]:
    """Obtiene la lista ordenada de páginas HTML en español del Denzinger."""
    print("[*] Analizando el sumario del Denzinger en clerus.org...")
    cliente = session or requests.Session()
    resp = cliente.get(url_sumario, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if resp.status_code == 200:
        html = decodificar_html_clerus(resp.content)
        paginas = parsear_sumario_denzinger(html, base_url=BASE_URL_CLERUS)
        if paginas:
            print(f"[*] Se detectaron {len(paginas)} páginas del Denzinger en español.\n")
            return paginas

    # Fallback: recorrer cadena `Siguiente` comenzando en `fe3.htm`.
    print("[!] Sumario no disponible; recorriendo enlace 'Siguiente' desde fe3.htm...")
    paginas = []
    actual: str | None = url_inicio
    vistas: set[str] = set()
    while actual and actual not in vistas:
        vistas.add(actual)
        paginas.append(actual)
        r = cliente.get(actual, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if r.status_code != 200:
            break
        actual = obtener_siguiente_pagina(decodificar_html_clerus(r.content), base_url=BASE_URL_CLERUS)
    return paginas


def ejecutar_scraping_denzinger(
    limite_paginas: int | None = None,
    pausa_segundos: float = 0.4,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[list[dict], list[dict]]:
    """Ejecuta el scraping secuencial de todas las páginas en español del Denzinger."""
    session = requests.Session()
    paginas = obtener_paginas_denzinger(session=session, timeout=timeout)
    if limite_paginas is not None:
        paginas = paginas[:limite_paginas]

    corpus: list[dict] = []
    errores: list[dict] = []
    # Estado compartido entre páginas consecutivas para no perder el Concilio/Papa actual.
    estado_contexto = {"bloque": "", "documento": "", "subseccion": ""}

    for i, url_pagina in enumerate(paginas, start=1):
        print(f"[{i}/{len(paginas)}] Extrayendo Denzinger: {url_pagina.rsplit('/', 1)[-1]}")
        try:
            resp = session.get(url_pagina, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if resp.status_code != 200:
                raise ConnectionError(f"Fallo HTTP {resp.status_code} en: {url_pagina}")
            html = decodificar_html_clerus(resp.content)
            items = parsear_pagina_denzinger(html, url_pagina=url_pagina, estado_contexto=estado_contexto)
            corpus.extend(items)
        except Exception as exc:
            print(f"  [!] Error en {url_pagina}: {exc}")
            errores.append({"url": url_pagina, "motivo": str(exc)})
        if pausa_segundos > 0:
            time.sleep(pausa_segundos)

    if not corpus:
        raise RuntimeError("No se pudo extraer ningún numeral del Denzinger.")

    return corpus, errores


def obtener_corpus_denzinger(
    modo: str = "estatico",
    archivo_backup: str = "corpus_denzinger_v1.json",
    max_intentos: int = 3,
    limite_paginas: int | None = None,
    pausa_segundos: float = 0.4,
) -> dict | None:
    """Gestor Bronze del corpus Denzinger con interruptor `estatico` / `dinamico`."""
    settings = obtener_configuraciones()
    carpeta_salida = resolver_ruta(settings.paths.raw_corpus_dir)
    ruta_completa = os.path.join(carpeta_salida, archivo_backup)

    if modo == "estatico":
        print(f"[*] MODO ESTÁTICO: Cargando Denzinger desde '{ruta_completa}'...")
        if os.path.exists(ruta_completa):
            with open(ruta_completa, "r", encoding="utf-8") as f:
                return json.load(f)
        print(f"[!] Aviso: No se encontró '{ruta_completa}'. Ejecuta en modo 'dinamico' primero.")
        return None

    if modo == "dinamico":
        print("\n[*] MODO DINÁMICO: Extrayendo Denzinger desde clerus.org...")
        for intento in range(1, max_intentos + 1):
            try:
                corpus_fresco, errores = ejecutar_scraping_denzinger(
                    limite_paginas=limite_paginas,
                    pausa_segundos=pausa_segundos,
                )
                os.makedirs(carpeta_salida, exist_ok=True)
                documento_maestro = {
                    "nivel_jerarquico": 1,
                    "tipo_corpus": "corpus_denzinger",
                    "fuente": "Denzinger - Símbolos, Definiciones y Declaraciones de la Iglesia",
                    "url_origen": START_URL_DENZINGER,
                    "fecha_generacion": datetime.now().strftime("%Y-%m-%d-%H:%M:%S"),
                    "total_numerales": len(corpus_fresco),
                    "total_errores": len(errores),
                    "errores_extraccion": errores,
                    "datos": corpus_fresco,
                }
                with open(ruta_completa, "w", encoding="utf-8") as f:
                    json.dump(documento_maestro, f, ensure_ascii=False, indent=4)

                print(
                    f"\n[+] ¡ÉXITO! Denzinger guardado en '{ruta_completa}' "
                    f"({len(corpus_fresco)} numerales, {len(errores)} avisos)."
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
    resultado = obtener_corpus_denzinger(modo="dinamico", archivo_backup="corpus_denzinger_v1.json")
    if resultado:
        print(f"\n[+] Motor Denzinger finalizado: {resultado.get('total_numerales', 0)} numerales.")
