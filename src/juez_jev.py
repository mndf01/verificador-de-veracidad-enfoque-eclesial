"""Juez JEV — arbitro de calibracion sobre el veredicto del verificador.

Jev es un "System One model" de TypeSafe: NO genera texto. Se le envía `state`
(contenido a evaluar) + `questions` tipadas y devuelve respuestas tipadas con
probabilidades calibradas y `confidence` (certeza). La API es:

    POST https://api.typesafe.ai/v1/systemone
    Authorization: Bearer <TYPESAFE_API_KEY>

Primitivas usadas aquí:

  * Noul   -> probabilidad de "sí" en [0,1] (0=no, 1=sí, 0.5=duda).
  * Choice -> opción elegida + probabilidad por opción + confidence.

Este módulo implementa TRES funciones del arbitro:

  A) Detectar si una noticia PERTENECE al corpus canónico (Noul + umbrales).
  B) Clasificar el veredicto (Choice) + Companion Noul que pregunta si alguna
     clase encaja, para saber cuándo el contenido no pertenece a ninguna.
  C) Filtrar las evidencias recuperadas por el RAG (Noul "es relevante"/"es
     útil") antes de puntuarlas con el IVR.

Todo es ABSTRACTO respecto a Chroma/SBERT: consume el contrato de evidencias de
`chromaDB.consultar()` y devuelve dicts planos. Si Jev está deshabilitado o no
hay API key, cada función devuelve un resultado neutro (no rompe el pipeline).

La API key se lee de `TYPESAFE_API_KEY` (variable de entorno). La llamada HTTP
se hace con `requests` (ya es dependencia del proyecto), sin añadir nada nuevo —
importante porque el destino final es un plugin de Chrome que se apoya en este
servicio.
"""
from __future__ import annotations

import os
from typing import Any

import requests

# Estrategia de activacion: solo se llama a la API si Jev está habilitado Y hay key.
_END = "https://api.typesafe.ai/v1/systemone"

# Umbrales de lectura del Noul "pertenece al corpus" (probabilidad de 'sí').
#   >= UMBRAL_SI -> pertenece
#   <= UMBRAL_NO -> no pertenece
#   (entre)      -> duda
UMBRAL_SI = 0.70
UMBRAL_NO = 0.30
CONFIANZA_MINIMA = 0.5


# ----------------------------------------------------------------------------------------
# Cliente HTTP (minimo y aislado)
# ----------------------------------------------------------------------------------------

def _api_key() -> str:
    """Lee la API key de TypeSafe del entorno."""
    return os.environ.get("TYPESAFE_API_KEY", "").strip()


def _habilitado(config=None) -> bool:
    """Jev está activo si el toggle (runtime o config.toml) está ON y hay API key.

    El panel admin puede encender/apagar JEV en caliente (guardado en SQLite).
    Ese override solo se consulta cuando `config` es None (uso normal); si se pasa
    un `config` explícito (pruebas), se respeta ese valor.
    """
    if config is None:
        from config import obtener_configuraciones
        config = obtener_configuraciones().jev
        override = None
        try:
            from src.admin.config_runtime import jev_activo
            override = jev_activo()
        except Exception:
            override = None
        habilitado_cfg = override if override is not None else bool(getattr(config, "habilitado", True))
    else:
        habilitado_cfg = bool(getattr(config, "habilitado", True))
    return habilitado_cfg and bool(_api_key())


def _endpoint(config=None) -> str:
    if config is None:
        from config import obtener_configuraciones
        config = obtener_configuraciones().jev
    return getattr(config, "endpoint", _END) or _END


def _timeout(config=None) -> float:
    if config is None:
        from config import obtener_configuraciones
        config = obtener_configuraciones().jev
    return float(getattr(config, "timeout", 15.0) or 15.0)


def _modelo(config=None) -> str:
    if config is None:
        from config import obtener_configuraciones
        config = obtener_configuraciones().jev
    return getattr(config, "modelo", "jev-latest") or "jev-latest"


def _llamar(state: dict, questions: dict, config=None) -> dict:
    """Una llamada a la API System One. Devuelve el JSON parseado o lanza.

    :param state: contenido a evaluar (objeto con nombre -> valor).
    :param questions: dict id_pregunta -> {"type", "instructions", ...}.
    :raises requests.RequestException: si falla la red o la API responde mal.
    """
    payload = {
        "model": _modelo(config),
        "state": state,
        "questions": questions,
    }
    resp = requests.post(
        _endpoint(config),
        json=payload,
        headers={"Authorization": f"Bearer {_api_key()}"},
        timeout=_timeout(config),
    )
    resp.raise_for_status()
    return resp.json()


# ----------------------------------------------------------------------------------------
# Resultado neutral (cuando Jev no está disponible)
# ----------------------------------------------------------------------------------------

def resultado_neutro() -> dict:
    """Resultado que no altera el veredicto: Jev ausente, no rompe el flujo."""
    return {
        "disponible": False,
        "pertenece_alcuerpo": None,
        "noul_pertenece": None,
        "veredicto_jev": None,
        "confianza": None,
        "probabilidades": {},
        "companion_noul": None,
        "evidencias_filtradas": None,
        "motivo": "Jev deshabilitado o sin API key",
    }


# ----------------------------------------------------------------------------------------
# A) Detectar si la premisa pertenece al corpus
# ----------------------------------------------------------------------------------------

def clasificar_pertenencia(premisa: str, evidencias: list[dict] | None = None,
                           config=None) -> dict:
    """Juzga si la premisa trata un tema cubierto por el corpus canónico y su clase.

    Hace UNA llamada con tres preguntas en paralelo (barato y rápido):

      * `pertenece_alcuerpo` (Noul): ¿el tema de la noticia está cubierto por el
        corpus canónico (doctrina, derecho canónico, magisterio, moral)?
      * `veredicto_jev` (Choice): proximo / distante / no_definido, con confianza.
      * `clase_encaja` (Noul, "companion"): ¿alguna de esas clases describe bien
        la noticia? Así distinguimos "no pertenece" de "no sé".

    :return: dict plano con los campos listados en `resultado_neutro()` más
        `disponible=True` cuando se pudo consultar a Jev.
    """
    if not _habilitado(config):
        return resultado_neutro()

    evid_summary = ""
    if evidencias:
        evid_summary = "\n".join(
            f"- [{e.get('cita', 's/c')}] {str(e.get('texto', ''))[:200]}"
            for e in evidencias[:5]
        )

    state = {
        "premisa": premisa,
        "evidencias_recuperadas": evid_summary,
    }
    questions = {
        "pertenece_alcuerpo": {
            "type": "noul",
            "instructions": (
                "¿La premisa trata un tema cubierto por el corpus canónico de la "
                "Iglesia Católica (doctrina, derecho canónico, magisterio, moral)?"
            ),
            "criteria": {
                "true": "La premisa habla de doctrina, derecho canónico, liturgia, "
                        "sacramentos, magisterio o moral de la Iglesia Católica.",
                "false": "La premisa habla de un tema ajeno (deportes, política "
                         "general, economía, tecnología, etc.) sin relación con la "
                         "doctrina o normativa eclesial.",
            },
        },
        "veredicto_jev": {
            "type": "choice",
            "instructions": "¿Cuál es el veredicto más ajustado de la premisa?",
            "criteria": {
                "proximo": "La premisa coincide con lo que el corpus enseña/norma.",
                "distante": "La premisa es de ámbito eclesial pero el corpus no la respalda.",
                "no_definido": "El corpus no cubre el tema de la premisa.",
            },
        },
        "clase_encaja": {
            "type": "noul",
            "instructions": "¿Alguna de las clases (proximo, distante, no_definido) describe bien esta premisa?",
            "criteria": {
                "true": "La premisa encaja claramente en una de las tres clases.",
                "false": "La premisa es ambigua o no encaja en ninguna clase.",
            },
        },
    }

    try:
        resp = _llamar(state, questions, config)
    except requests.RequestException:
        return resultado_neutro()

    respuestas = resp.get("answers", {})

    noul = respuestas.get("pertenece_alcuerpo", {}).get("noul")
    choice = respuestas.get("veredicto_jev", {})
    companion = respuestas.get("clase_encaja", {}).get("noul")

    return {
        "disponible": True,
        "pertenece_alcuerpo": _umbral_noul(noul),
        "noul_pertenece": _a_float(noul),
        "veredicto_jev": choice.get("choice"),
        "confianza": _a_float(choice.get("confidence")),
        "probabilidades": choice.get("probabilities", {}),
        "companion_noul": _a_float(companion),
        "evidencias_filtradas": None,
        "motivo": None,
    }


def _a_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f
    except (TypeError, ValueError):
        return None


def _umbral_noul(noul) -> str | None:
    """Traduce un Noul a 'pertenece' / 'no_pertenece' / 'duda' (o None)."""
    if noul is None:
        return None
    v = float(noul)
    if v >= UMBRAL_SI:
        return "pertenece"
    if v <= UMBRAL_NO:
        return "no_pertenece"
    return "duda"


# ----------------------------------------------------------------------------------------
# C) Filtrar evidencias recuperadas por el RAG
# ----------------------------------------------------------------------------------------

def filtrar_evidencias(premisa: str, evidencias: list[dict], config=None) -> list[dict]:
    """Devuelve solo las evidencias relevantes/útiles según Jev.

    Por cada evidencia se pregunta (Noul) si es relevante a la premisa y si aporta
    información útil para verificar la afirmación. Se conserva la evidencia si
    AMBAS superan el umbral de "sí". Si Jev no está disponible, se devuelven todas
    (no se filtra nada: el contrato actual no pierde señal).

    :return: subconjunto de `evidencias` (mismo formato).
    """
    if not evidencias or not _habilitado(config):
        return list(evidencias)

    cuestiones = {
        "relevante": {
            "type": "noul",
            "instructions": "¿La evidencia `evidencia.texto` es relevante para verificar la premisa `premisa`?",
        },
        "util": {
            "type": "noul",
            "instructions": "¿La evidencia `evidencia.texto` aporta información útil para confirmar o refutar la premisa `premisa`?",
        },
    }

    conservadas: list[dict] = []
    for evidencia in evidencias:
        state = {
            "premisa": premisa,
            "evidencia": {
                "cita": evidencia.get("cita", ""),
                "texto": str(evidencia.get("texto", ""))[:400],
            },
        }
        try:
            resp = _llamar(state, cuestiones, config)
        except requests.RequestException:
            conservadas.append(evidencia)  # ante fallo, no se descarta señal
            continue
        respuestas = resp.get("answers", {})
        relevante = _a_float(respuestas.get("relevante", {}).get("noul"))
        util = _a_float(respuestas.get("util", {}).get("noul"))
        if relevante is not None and util is not None and relevante >= UMBRAL_SI and util >= UMBRAL_SI:
            conservadas.append(evidencia)

    return conservadas if conservadas else list(evidencias)


# ----------------------------------------------------------------------------------------
# Orquestador: un veredicto calibrado a partir del RF + Jev
# ----------------------------------------------------------------------------------------

def arbitrar(premisa: str, veredicto_rf: str, probabilidad_rf: float | None,
             evidencias: list[dict] | None = None, config=None,
             probabilidades_rf: dict[str, float] | None = None) -> dict:
    """Combina ML (Random Forest) y JEV en un ensamble ponderado.

    El objetivo es la "fuerza combinada de ambos modelos": ninguno anula al otro,
    se promedian sus distribuciones de probabilidad sobre las tres clases
    (proximo, distante, no_definido).

    Reglas:
      * Si Jev no está disponible -> se conserva el veredicto del RF (sin cambios).
      * Duda de pertenencia (Noul intermedio) -> confianza baja, pero se conserva
        el voto del RF (no se fuerza nada, se marca como "dudoso").
      * "No pertenece" con Noul alto -> sesgo fuerte hacia `no_definido` (el corpus
        no cubre el tema), independiente del RF.
      * Si pertenece y ambas distribuciones disponibles -> promedio ponderado
        (50 % RF, 50 % JEV) de las probabilidades; gana la clase con mayor valor.

    :param probabilidades_rf: distribución del RF sobre las 3 clases (predict_proba),
        p. ej. {"proximo": 0.8, "distante": 0.1, "no_definido": 0.1}.
    :return: dict con `veredicto`, `confianza`, `probabilidades` combinadas,
        `motivo`, `jev` (detalle), y `contribucion` (de dónde salió cada señal).
    """
    jev = clasificar_pertenencia(premisa, evidencias, config)
    if not jev["disponible"]:
        return {
            "veredicto": veredicto_rf,
            "confianza": probabilidad_rf,
            "probabilidades": probabilidades_rf or {},
            "motivo": "Jev no disponible; se conserva el veredicto del Random Forest.",
            "jev": jev,
        }

    pertenece = jev["pertenece_alcuerpo"]
    noul = jev["noul_pertenece"]
    conf_jev = jev["confianza"]
    probs_jev = jev.get("probabilidades") or {}

    # Caso especial: Jev dice con seguridad que NO pertenece al corpus.
    if pertenece == "no_pertenece":
        return {
            "veredicto": "no_definido",
            # `noul` es la probabilidad de que SÍ pertenezca; la confianza en que NO, su complemento.
            "confianza": 1.0 - noul,
            "probabilidades": {"proximo": 0.0, "distante": 0.0, "no_definido": 1.0},
            "motivo": "Jev determinó que la premisa no pertenece al corpus canónico.",
            "jev": jev,
            "contribucion": "jev",
        }

    # Si no hay distribución del RF, cae al voto simple (compatibilidad).
    if not probabilidades_rf:
        veredicto_final = veredicto_rf
        conf_final = conf_jev if conf_jev is not None else probabilidad_rf
        probs_final = probs_jev or ({"proximo": 0, "distante": 0, "no_definido": 0}
                                    if False else {veredicto_rf: 1.0})
        dudoso = pertenece == "duda"
        return {
            "veredicto": veredicto_final,
            "confianza": conf_final,
            "probabilidades": probs_jev or {},
            "motivo": "Jev en duda; se conserva el voto del RF." if dudoso else "Ensamble con distribución parcial.",
            "jev": jev,
            "contribucion": "rf",
        }

    # --- Ensemble real: promedio ponderado RF + JEV ---------------------------
    # Ambas distribuciones deben cubrir las mismas 3 clases.
    clases = ["proximo", "distante", "no_definido"]
    combinadas: dict[str, float] = {}
    for c in clases:
        p_rf = float(probabilidades_rf.get(c, 0.0))
        p_jev = float(probs_jev.get(c, 0.0))
        combinadas[c] = 0.5 * p_rf + 0.5 * p_jev

    veredicto_final = max(combinadas, key=combinadas.get)
    conf_final = combinadas[veredicto_final]

    dudoso = pertenece == "duda" or (conf_jev is not None and conf_jev < CONFIANZA_MINIMA)

    return {
        "veredicto": veredicto_final,
        "confianza": conf_final,
        "probabilidades": combinadas,
        "motivo": ("Ensamble RF+JEV (Jev dudoso, se conserva el peso del RF)." if dudoso
                   else "Ensamble RF+JEV combinado."),
        "jev": jev,
        "contribucion": "ensemble",
        "rf": dict(probabilidades_rf),
        "jev_probs": dict(probs_jev),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Prueba el arbitro Jev sobre una premisa.")
    ap.add_argument("premisa", help="Premisa a evaluar con Jev.")
    args = ap.parse_args()

    resultado = clasificar_pertenencia(args.premisa)
    print(f"disponible         : {resultado['disponible']}")
    print(f"pertenece_alcorpus : {resultado['pertenece_alcuerpo']} "
          f"(noul={resultado['noul_pertenece']})")
    print(f"veredicto_jev      : {resultado['veredicto_jev']} "
          f"(conf={resultado['confianza']})")
    print(f"companion_noul     : {resultado['companion_noul']}")
    print(f"motivo             : {resultado['motivo']}")
