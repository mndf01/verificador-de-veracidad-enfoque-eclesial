"""Del `ResultadoEvaluacion` del orquestador a lo que muestra la web.

La web está pensada para el usuario final: muestra el veredicto y la noticia con
las partes que coinciden con el corpus resaltadas, sin los valores internos del
modelo (IVR, señales, conceptos del tesauro).

Las partes resaltadas salen de `resultado.premisas_destacadas`
(`evaluar_ventanas_destacadas` en `src/orquestador.py`). Cada premisa indica su
tramo en palabras (`palabra_inicio`/`palabra_fin`) del texto evaluado, contadas
como `texto.split()`; aquí se recorre el texto con la misma división para marcar
esos tramos sin perder los saltos de párrafo.
"""
from __future__ import annotations

import re

from src.cli.chat import PREFIJOS_URL
from src.cli.ui import ESTILO_VEREDICTO, SENTENCIAS

# Tono de color (clave de `TONOS` en macros.html) por veredicto. Mismos colores que el CLI.
TONO_VEREDICTO = {
    "proximo": "emerald",
    "distante": "amber",
    "no_definido": "sky",
}

# Etiqueta corta del veredicto de cada fragmento (en la ventana emergente).
ETIQUETA_FRAGMENTO = {
    "proximo": "Próximo al corpus",
    "distante": "Distante del corpus",
    "no_definido": "Tema no cubierto",
}

_ESPACIOS = re.compile(r"(\s+)")
_PALABRA_MAYUS = re.compile(r"\b(?![IVXLCDM]+\b)[A-ZÁÉÍÓÚÑÜ]{2,}\b")
_INICIO_TITULO = re.compile(r"(^|[–—-]\s|:\s)([a-záéíóúñ])")


def segmentar_texto(texto: str, premisas: list[dict]) -> list[dict]:
    """Parte `texto` en tramos consecutivos, marcando los que caen en una premisa.

    Las ventanas consecutivas se solapan, así que una palabra puede pertenecer a
    dos premisas: se asigna a la de mayor IVR (la coincidencia más fuerte).

    :param premisas: lista de premisas destacadas (con `palabra_inicio`,
        `palabra_fin` e `ivr`).
    :return: lista de `{"texto": str, "premisa": int | None, "inicio": bool}`, donde
        `premisa` es la posición en `premisas` (None = texto sin coincidencia) e
        `inicio` marca el primer tramo de cada premisa (ahí se dibuja su número).
        Concatenar los `texto` reproduce exactamente el texto original.
    """
    if not texto:
        return []

    def duena(i_palabra: int) -> int | None:
        mejor, mejor_ivr = None, -1.0
        for k, p in enumerate(premisas):
            if p["palabra_inicio"] <= i_palabra < p["palabra_fin"] and p["ivr"] > mejor_ivr:
                mejor, mejor_ivr = k, p["ivr"]
        return mejor

    tramos: list[dict] = []
    vistas: set[int] = set()

    def agregar(fragmento: str, premisa: int | None) -> None:
        if tramos and tramos[-1]["premisa"] == premisa:
            tramos[-1]["texto"] += fragmento
        else:
            inicio = premisa is not None and premisa not in vistas
            if premisa is not None:
                vistas.add(premisa)
            tramos.append({"texto": fragmento, "premisa": premisa, "inicio": inicio})

    tokens = [t for t in _ESPACIOS.split(texto) if t]
    i_palabra = 0
    pendiente = ""          # espacios entre dos palabras: se deciden al ver la siguiente
    for token in tokens:
        if token.isspace():
            pendiente += token
            continue
        actual = duena(i_palabra)
        if pendiente:
            # El espacio queda dentro del resaltado solo si une dos palabras de la misma premisa.
            anterior = tramos[-1]["premisa"] if tramos else None
            agregar(pendiente, actual if anterior == actual else None)
            pendiente = ""
        agregar(token, actual)
        i_palabra += 1
    if pendiente:
        agregar(pendiente, None)
    return tramos


def _contexto_corto(contexto: str | None) -> str | None:
    """Último nivel de la ruta jerárquica ("Libro II > … > Art. 2 – De los obispos")."""
    if not contexto:
        return None
    ultimo = contexto.split(" > ")[-1].strip()
    # Los títulos del corpus vienen en mayúsculas: se pasan a minúsculas (salvo números
    # romanos y siglas cortas) y se capitaliza el inicio de cada parte del título.
    ultimo = _PALABRA_MAYUS.sub(lambda m: m.group(0).lower(), ultimo)
    return _INICIO_TITULO.sub(lambda m: m.group(1) + m.group(2).upper(), ultimo)


def _vista_premisa(p: dict, numero: int) -> dict:
    clase = p.get("veredicto")
    return {
        "numero": numero,
        "veredicto": ETIQUETA_FRAGMENTO.get(clase) if clase else None,
        "tono": TONO_VEREDICTO.get(clase, "stone"),
        "evidencias": [
            {
                "cita": ev.get("cita") or "—",
                "contexto": _contexto_corto(ev.get("contexto")),
                "texto": (ev.get("texto") or "").strip(),
                "es_pdf": ev.get("origen") == "PDF",
                "url": ev.get("url_origen"),
            }
            for ev in p.get("evidencias") or []
        ],
    }


def vista_resultado(resultado, consulta: str, rid: str, nombre_pdf: str | None = None) -> dict:
    """Convierte un `ResultadoEvaluacion` en un dict listo para la plantilla.

    :param rid: identificador único del resultado en la página (enlaza cada tramo
        resaltado con su detalle).
    """
    es_url = consulta.lower().startswith(PREFIJOS_URL)
    url = (consulta if consulta.lower().startswith("http") else f"https://{consulta}") if es_url else None

    if not resultado.ok:
        return {
            "ok": False,
            "errores": resultado.errores or ["No se pudo completar la evaluación."],
            "url": url,
        }

    clase = resultado.veredicto or "no_definido"
    _, icono, etiqueta = ESTILO_VEREDICTO.get(clase, ("white", "?", clase.upper()))
    premisas = resultado.premisas_destacadas or []
    texto = resultado.premisa or ""

    return {
        "ok": True,
        "rid": rid,
        "tono": TONO_VEREDICTO.get(clase, "stone"),
        "icono": icono,
        "etiqueta": etiqueta,
        "sentencia": SENTENCIAS.get(clase, "Veredicto no reconocido."),
        "probabilidad": resultado.probabilidad,
        "url": url,
        "titular": resultado.titular_sugerido,
        "es_noticia": es_url,
        "tramos": segmentar_texto(texto, premisas),
        "premisas": [_vista_premisa(p, n) for n, p in enumerate(premisas, 1)],
        "nombre_pdf": nombre_pdf,
    }
