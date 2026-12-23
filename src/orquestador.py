"""Orquestador del verificador de veracidad (capa lógica, sin I/O de terminal).

Une en un solo flujo las piezas desacopladas del proyecto:

    URL ──► web_extractor ──► premisa ──► RAG (corpus base + opcional PDF
         de expansión dinámica) ──► IVR ──► Random Forest ──► veredicto

Esta capa es PURA respecto a la terminal: no hace `input()` ni `print()` (salvo
mensajes de estado vía un logger opcional). Así se puede probar con dobles
(igual que `test_web_extractor`) y la interfaz (`src/cli/`) queda como una capa
fina de parseo de argumentos sobre estas funciones.

Toda función acepta inyectar sus dependencias reales (por ejemplo, inyectar una
función `extraer` falsa o un `calcular_ivr` falso) para poder testear el flujo
inclusive sin red y sin Chroma. Esto repite el patrón de dobles que ya usa el
resto del proyecto (`ColeccionFalso`, `ClienteFalso`, `fetch_url`).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

# Asignaciones de nivel_autoridad numérico → etiqueta legible (para la presentación).
NIVEL_AUTORIDAD_LABEL = {
    0.33: "Nivel 1 (local / expansión dinámica)",
    0.55: "Nivel 2 — Compendio DSI (magisterial)",
    0.66: "Nivel 2 (nacional)",
    0.70: "Nivel 2 — Decreto / Declaración (Vaticano II)",
    0.85: "Nivel 3 — Constitución (Vaticano II)",
    1.0: "Nivel 3 (universal — Código de Derecho Canónico)",
}

# Veredictos posibles del Random Forest (coinciden con rf.CLASES_VEREDICTO).
VEREDICTOS = ("proximo", "distante", "no_definido")

# Etiquetas en español para la interfaz.
VEREDICTO_ESP = {
    "proximo": "próximo al corpus",
    "distante": "distante del corpus",
    "no_definido": "no definido (el corpus no cubre el tema)",
}

# Mapeo de sentencia de usuario según el veredicto (mensaje y tono).
#
# IMPORTANTE: el sistema mide SIMILITUD con el corpus, no verdad absoluta.
# Por eso ninguna sentencia habla de "verdadero" ni "falso".
#
# `distante` deliberadamente NO afirma que la noticia sea del ámbito eclesial: solo
# dice que el corpus no la respalda. Una noticia política puede caer aquí sin ser
# eclesial, y el texto no debe presuponer lo contrario.
_SENTENCIA = {
    "proximo": "El contenido trata los mismos temas que el corpus doctrinal y en términos "
               "compatibles con el magisterio y la normativa.",
    "distante": "El corpus no respalda esta noticia: no se encontró correspondencia suficiente "
                "con el magisterio ni con la normativa. Puede ser un tema que el corpus trata "
                "de otro modo, o un tema que no cubre.",
    "no_definido": "El corpus no cubre el tema de esta noticia: no hay base de comparación "
                   "para pronunciarse sobre ella.",
}


@dataclass
class ResultadoEvaluacion:
    """Informe completo que devuelve `evaluar_noticia()` para mostrar en la interfaz."""

    premisa: str
    titular_sugerido: str | None = None
    url: str | None = None
    ok: bool = False
    veredicto: str | None = None          # "proximo" | "distante" | "no_definido"
    probabilidad: float | None = None     # confianza del RF en la clase ganadora
    probabilidades: dict[str, float] = field(default_factory=dict)
    informe_ivr: dict = field(default_factory=dict)
    errores: list[str] = field(default_factory=list)
    jev: dict | None = None               # detalle del arbitro Jev (si esta disponible)
    # Ventanas de la noticia que coinciden con el corpus (ver `evaluar_ventanas_destacadas`).
    # Solo se rellena si se pide con `evaluar_noticia(..., con_premisas_destacadas=True)`.
    premisas_destacadas: list[dict] = field(default_factory=list)


def _etiqueta_veredicto(clase: str) -> str:
    """Convierte el veredicto crudo del RF en etiqueta en español para la interfaz."""
    return VEREDICTO_ESP.get(clase, clase)


def _mensaje_veredicto(clase: str) -> str:
    """Sentencia humana derivada del veredicto (para imprimir en grande)."""
    return _SENTENCIA.get(clase, "Veredicto desconocido.")


def _invocar_ivr(calcular_ivr_fn: Callable, premisa: str, n_resultados: int, consultar_fn=None) -> dict | None:
    """Invoca `calcular_ivr` con soporte opcional para `consultar_fn` y `n_resultados`.

    Si en pruebas se inyectó un doble con firma `f(premisa)`, cae con gracia a un
    solo argumento posicional.
    """
    if not isinstance(premisa, str):
        return None
    if consultar_fn is not None:
        try:
            return calcular_ivr_fn(premisa, n_resultados=n_resultados, consultar_fn=consultar_fn)
        except TypeError:
            return calcular_ivr_fn(premisa)
    return calcular_ivr_fn(premisa)


def _ivr_por_ventana(
    premisa: str,
    calcular_ivr_fn: Callable,
    n_resultados: int,
    consultar_fn=None,
) -> list[tuple[str, dict | None]]:
    """Trocea la premisa en ventanas deslizantes (175/50) y calcula el IVR de cada una.

    :return: lista de pares (texto de la ventana, informe IVR o None), en el orden
        en que aparecen en la noticia. Lista vacía si la premisa no tiene texto.
    """
    from src.dataset.generador import SOLAPE_PALABRAS, VENTANA_PALABRAS, ventanas

    return [
        (ventana, _invocar_ivr(calcular_ivr_fn, ventana, n_resultados, consultar_fn))
        for ventana in ventanas(premisa, VENTANA_PALABRAS, SOLAPE_PALABRAS)
    ]


def _agregar_ventanas(
    por_ventana: list[tuple[str, dict | None]],
) -> tuple[dict | None, dict[str, float]]:
    """Agrega los informes de todas las ventanas en (informe de la mejor, features del RF).

    Es la misma agregación (`agregar_features`) empleada al construir el dataset de
    entrenamiento. Las features salen de TODAS las ventanas; el informe devuelto es
    el de la ventana con mayor IVR, más la unión de conceptos y `n_ventanas`.
    """
    from src.dataset.agregacion import agregar_features
    from src.dataset.generador import NoticiaProcesada

    if not por_ventana:
        return None, {}

    mejor_informe: dict | None = None
    mejor_ivr = -1.0
    ultimo_fallido: dict | None = None
    senales_max: dict[str, float] = {}
    conceptos: dict[str, str] = {}
    ventanas_detalle: list[dict] = []

    for i, (_ventana, inf) in enumerate(por_ventana):
        if not inf or not inf.get("ok"):
            ultimo_fallido = inf
            ventanas_detalle.append({"i": i, "ivr": 0.0, "ok": False})
            continue

        val = float(inf.get("ivr_max", 0.0))
        if val > mejor_ivr:
            mejor_ivr = val
            mejor_informe = inf

        for nombre, valor in (inf.get("senales_max") or {}).items():
            if valor is None:
                continue
            previo = senales_max.get(nombre)
            if previo is None or float(valor) > float(previo):
                senales_max[nombre] = float(valor)

        conceptos.update(inf.get("conceptos_premisa") or {})
        ventanas_detalle.append({
            "i": i,
            "ivr": val,
            "ok": True,
            "n_evidencias": inf.get("n_evidencias", 0),
        })

    if mejor_informe is None:
        return ultimo_fallido, {}

    noticia_proc = NoticiaProcesada(
        url="",
        categoria="",
        titulo="",
        ok=True,
        n_ventanas=len(por_ventana),
        senales_max=senales_max,
        conceptos_premisa=conceptos,
        ventanas_detalle=ventanas_detalle,
    )
    caracteristicas = agregar_features(noticia_proc)

    informe_final = dict(mejor_informe)
    informe_final["conceptos_premisa"] = conceptos
    informe_final["n_ventanas"] = len(por_ventana)
    return informe_final, caracteristicas


def _evaluar_con_ventanas(
    premisa: str,
    calcular_ivr_fn: Callable,
    n_resultados: int,
    consultar_fn=None,
) -> tuple[dict | None, dict[str, float]]:
    """Evalúa la premisa con las mismas ventanas deslizantes (175/50) y agregación
    (`agregar_features`) empleadas al construir el dataset de entrenamiento.

    Esto elimina la desalineación entrenamiento/inferencia (*train/serve skew*):
    el Random Forest recibe un vector en ℝ¹² con la misma distribución que durante
    el entrenamiento, mientras que la interfaz muestra las evidencias trazables de
    la ventana más informativa y la unión de conceptos canónicos del artículo.
    """
    return _agregar_ventanas(_ivr_por_ventana(premisa, calcular_ivr_fn, n_resultados, consultar_fn))


# Umbral de IVR por ventana a partir del cual una parte de la noticia se muestra como
# "premisa con coincidencia". Medido sobre las 36.989 ventanas de data/cache_ivr.jsonl:
# 0.55 es el percentil 95 (0.60 es el p99 y deja sin premisas al 97 % de las noticias).
UMBRAL_VENTANA_DESTACADA = 0.55

# Evidencias del corpus que se devuelven por cada premisa destacada.
MAX_EVIDENCIAS_POR_PREMISA = 3


def _features_ventana(inf: dict) -> dict[str, float]:
    """Features del RF para UNA ventana, tratada como una noticia de una sola ventana.

    Usa la misma `agregar_features` que el entrenamiento; así el vector tiene la
    forma que el modelo espera (equivale a una noticia corta del dataset).
    """
    from src.dataset.agregacion import agregar_features
    from src.dataset.generador import NoticiaProcesada

    return agregar_features(NoticiaProcesada(
        url="",
        categoria="",
        titulo="",
        ok=True,
        n_ventanas=1,
        senales_max=dict(inf.get("senales_max") or {}),
        conceptos_premisa=dict(inf.get("conceptos_premisa") or {}),
        ventanas_detalle=[{
            "i": 0,
            "ivr": float(inf.get("ivr_max", 0.0)),
            "ok": True,
            "n_evidencias": inf.get("n_evidencias", 0),
        }],
    ))


def _evidencia_para_interfaz(ev: dict) -> dict:
    """Reduce una evidencia del IVR a los campos que necesita la interfaz."""
    senales = ev.get("senales") or {}
    return {
        "cita": ev.get("cita") or "—",
        "texto": ev.get("texto") or "",
        "contexto": ev.get("contexto"),
        "categoria": ev.get("categoria"),
        "nivel_autoridad": ev.get("nivel_autoridad"),
        "nivel_label": _nivel_label(ev.get("nivel_autoridad")),
        "origen": "PDF" if ev.get("origen") == "expansion_dinamica" else "corpus",
        "url_origen": ev.get("url_origen"),
        "ivr": float(ev.get("ivr") or 0.0),
        "senales": {
            nombre: senales.get(nombre)
            for nombre in ("sb", "literal", "ontologico", "autoridad")
        },
    }


def evaluar_ventanas_destacadas(
    premisa: str,
    calcular_ivr_fn: Callable,
    n_resultados: int,
    consultar_fn=None,
    *,
    umbral: float = UMBRAL_VENTANA_DESTACADA,
    max_evidencias: int = MAX_EVIDENCIAS_POR_PREMISA,
    modelo: dict | None = None,
    predecir: Callable[[object, object, list[float]], dict] | None = None,
) -> tuple[dict | None, dict[str, float], list[dict]]:
    """Igual que `_evaluar_con_ventanas`, pero además devuelve TODAS las ventanas
    cuyo IVR alcanza `umbral`, para mostrarlas en la interfaz web como premisas
    de la noticia que coinciden con el corpus.

    Los dos primeros valores son idénticos a los de `_evaluar_con_ventanas` (el
    veredicto global no cambia). El IVR se calcula una sola vez por ventana.

    Si se pasa `modelo` (el dict de `rf.cargar`), cada premisa destacada recibe
    además su propio veredicto del RF, evaluándola como una noticia de una sola
    ventana. El veredicto indica cercanía con el corpus (proximo / distante /
    no_definido), NO acuerdo o contradicción: el sistema no detecta postura.

    :param umbral: IVR mínimo (inclusive) de la ventana para considerarla destacada.
    :param max_evidencias: cuántas evidencias del corpus devolver por premisa.
    :param modelo: modelo RF ya cargado; None = sin veredicto por premisa.
    :param predecir: función de predicción inyectable (por defecto `rf.predecir`).
    :return: (informe_final, caracteristicas, premisas_destacadas). Cada premisa es:

        {
          "indice": int,              # número de ventana (0 = inicio de la noticia)
          "palabra_inicio": int,      # posición de la ventana en el texto, en palabras
          "palabra_fin": int,         #   (exclusiva); sirve para resaltar el tramo
          "texto": str,               # el fragmento de la noticia (≤175 palabras)
          "ivr": float,
          "conceptos": {id: categoría},  # conceptos del tesauro detectados en él
          "veredicto": str | None,       # "proximo" | "distante" | "no_definido"
          "veredicto_etiqueta": str | None,  # en español, para mostrar
          "probabilidad": float | None,
          "probabilidades": {clase: p},
          "error_veredicto": str | None,     # si falló la predicción de esta ventana
          "evidencias": [                    # las `max_evidencias` de mayor IVR
            {"cita", "texto", "contexto", "categoria", "nivel_autoridad",
             "nivel_label", "origen" ("corpus"|"PDF"), "url_origen", "ivr",
             "senales": {"sb", "literal", "ontologico", "autoridad"}},
          ],
        }

        La lista va en el orden en que aparecen en la noticia; está vacía si
        ninguna ventana alcanza el umbral. Ventanas consecutivas se solapan 50
        palabras, así que dos premisas seguidas pueden compartir texto.
    """
    from src.dataset.generador import SOLAPE_PALABRAS, VENTANA_PALABRAS

    por_ventana = _ivr_por_ventana(premisa, calcular_ivr_fn, n_resultados, consultar_fn)
    informe_final, caracteristicas = _agregar_ventanas(por_ventana)

    nombres_modelo: list[str] = []
    if modelo is not None:
        nombres_modelo = modelo.get("caracteristicas") or []
        if not nombres_modelo:
            from src.modelo.rf import CARACTERISTICAS_SIN_IVR as nombres_modelo
        if predecir is None:
            from src.modelo.rf import predecir as predecir

    total_palabras = len(premisa.split()) if premisa else 0
    paso = max(1, VENTANA_PALABRAS - SOLAPE_PALABRAS)
    destacadas: list[dict] = []

    for i, (ventana, inf) in enumerate(por_ventana):
        if not inf or not inf.get("ok"):
            continue
        ivr = float(inf.get("ivr_max", 0.0))
        if ivr < umbral:
            continue

        inicio = i * paso
        premisa_ventana = {
            "indice": i,
            "palabra_inicio": inicio,
            "palabra_fin": min(inicio + VENTANA_PALABRAS, total_palabras),
            "texto": ventana,
            "ivr": ivr,
            "conceptos": dict(inf.get("conceptos_premisa") or {}),
            "veredicto": None,
            "veredicto_etiqueta": None,
            "probabilidad": None,
            "probabilidades": {},
            "error_veredicto": None,
            "evidencias": [
                _evidencia_para_interfaz(ev)
                for ev in (inf.get("evidencias") or [])[:max(0, max_evidencias)]
            ],
        }

        if modelo is not None:
            features = _features_ventana(inf)
            x_row = [float(features.get(nombre, 0.0)) for nombre in nombres_modelo]
            try:
                pred = predecir(modelo["clf"], modelo["le"], x_row)
            except Exception as e:
                premisa_ventana["error_veredicto"] = f"{type(e).__name__}: {e}"
            else:
                clase = pred.get("clase")
                premisa_ventana["veredicto"] = clase
                premisa_ventana["veredicto_etiqueta"] = _etiqueta_veredicto(clase) if clase else None
                premisa_ventana["probabilidad"] = pred.get("probabilidad")
                premisa_ventana["probabilidades"] = pred.get("probabilidades", {})

        destacadas.append(premisa_ventana)

    return informe_final, caracteristicas, destacadas


# ----------------------------------------------------------------------------------------
# Núcleo del flujo
# ----------------------------------------------------------------------------------------

def evaluar_noticia(
    url: str,
    premisa: str | None = None,
    ruta_pdf: str | Path | None = None,
    premisa_modo: str = "cuerpo",
    *,
    extraer_contenido: Callable[[str], str | None] | None = None,
    extraer_titular: Callable[[str], str | None] | None = None,
    calcular_ivr: Callable[..., dict] | None = None,
    cargar_modelo: Callable[[str | Path], dict] | None = None,
    predecir: Callable[[object, object, list[float]], dict] | None = None,
    vector_caracteristicas: Callable[[dict], dict] | None = None,
    cargar_pdf_dinamico: Callable[[Path], object] | None = None,
    consultar_combinado: Callable[[str, int], list[dict]] | None = None,
    juez_jev: Callable[..., dict] | None = None,
    n_resultados: int = 5,
    con_premisas_destacadas: bool = False,
) -> ResultadoEvaluacion:
    """Evalúa una noticia completa: URL → texto → premisa → IVR → RF → veredicto.

    Es la función maestra que la interfaz (`src/cli/`) invoca. Acepta la premisa
    directamente (el que llama ya la ha confirmado/editado) o la deriva del
    titular extraído de la URL.

    :param url: URL absoluta de la noticia.
    :param premisa: texto de la afirmación a evaluar. Si es None, se propone el
        titular extraído de la URL como premisa candidata.
    :param ruta_pdf: opcional; PDF a cargar en sesión de expansión dinámica para
        ampliar el corpus de consulta (consultar_combinado).
    :param premisa_modo: qué texto se envía al IVR.
        * `"cuerpo"` (por defecto): el texto completo de la noticia. Es lo coherente
          con el entrenamiento, donde las features salen de ventanas del cuerpo.
        * `"titulo"`: solo el titular. Útil para comparaciones o URLs muy cortas.
    :param con_premisas_destacadas: si es True, rellena `resultado.premisas_destacadas`
        con las ventanas que coinciden con el corpus (cada una con su veredicto del RF).
        Reutiliza el IVR ya calculado por ventana: no repite consultas al corpus. El
        veredicto global es idéntico con o sin esta opción.
    :param ...: funciones inyectables (para pruebas y para personalizar I/O).
    :return: ResultadoEvaluacion con todo lo necesario para presentar el informe.
    """
    resultado = ResultadoEvaluacion(url=url, premisa=premisa or "")

    # ¿La premisa la dio el usuario o hay que derivarla del titular?
    premisa_derivada = premisa is None

    # 0. Función por defecto: extraer texto de la URL.
    if extraer_contenido is None:
        from src.web_extractor import extraer_contenido_url as extraer_contenido

    # 1. Obtener la premisa (confirmada o derivada del titular).
    texto = extraer_contenido(url)
    if not texto and not premisa:
        resultado.errores.append(
            "No se pudo extraer contenido de la URL, y no se proporcionó una premisa manual."
        )
        return resultado

    if premisa is None:
        # Deriva la premisa del titular (la interfaz la confirma/edita ANTES de llamar aquí).
        if extraer_titular is None:
            from src.web_extractor import extraer_titular as extraer_titular
        titular = extraer_titular(url)
        resultado.titular_sugerido = titular
        if not titular:
            resultado.errores.append(
                "No se pudo extraer un titular de la URL para usar como premisa."
            )
            return resultado
        premisa = titular
        resultado.premisa = premisa

    # 1b. Consistencia con el entrenamiento: el dataset se construye con ventanas del
    #     CUERPO COMPLETO de la noticia, no con el titular. Si aquí evaluáramos solo el
    #     titular, el RF recibiría features de otra distribución (un título de 10 palabras
    #     frente a ventanas de 175) y las predicciones no serían comparables.
    #
    #     IMPORTANTE: la sustitución por el cuerpo SOLO se aplica cuando la premisa se
    #     derivó del titular. Si quien llama pasó una premisa explícita, se respeta: es
    #     una decisión deliberada del usuario (p. ej. una afirmación concreta que quiere
    #     contrastar, o una consulta acotada al PDF cargado).
    if texto and premisa_modo == "cuerpo" and premisa_derivada:
        premisa = texto
        resultado.premisa = texto

    # 2. Calcular el IVR sobre la premisa (corpus base o combinado con expansión dinámica).
    #    En producción (vector_caracteristicas is None) se aplica la misma ventana deslizante
    #    (175 palabras, solape 50) + agregar_features() que en entrenamiento para eliminar el
    #    desajuste entrenamiento/inferencia (*train/serve skew*).
    if calcular_ivr is None:
        from src.vectorizacion.ivr import calcular_ivr as calcular_ivr

    # Las premisas destacadas llevan su propio veredicto del RF, así que el modelo se
    # carga antes del IVR. Si falla, se siguen calculando (sin veredicto por premisa) y
    # el paso 4 reporta el error como siempre.
    destacadas: list[dict] = []
    modelo_previo: dict | None = None
    calcular_destacadas = con_premisas_destacadas and vector_caracteristicas is None
    if calcular_destacadas:
        if cargar_modelo is None:
            from src.modelo.rf import cargar as cargar_modelo
        try:
            modelo_previo = cargar_modelo(modelo_ruta_por_defecto())
        except Exception:
            modelo_previo = None

    def _ejecutar_ivr(fn_consulta) -> tuple[dict | None, dict[str, float]]:
        nonlocal destacadas
        if calcular_destacadas:
            inf, car, destacadas = evaluar_ventanas_destacadas(
                premisa, calcular_ivr, n_resultados, fn_consulta,
                modelo=modelo_previo, predecir=predecir,
            )
            return inf, car
        if vector_caracteristicas is None:
            return _evaluar_con_ventanas(premisa, calcular_ivr, n_resultados, fn_consulta)
        inf = _invocar_ivr(calcular_ivr, premisa, n_resultados, fn_consulta)
        car = vector_caracteristicas(inf) if (inf and inf.get("ok")) else {}
        return inf, car

    resumen_pdf = None
    caracteristicas: dict[str, float] = {}
    if ruta_pdf is not None:
        ruta_pdf_obj = Path(ruta_pdf)
        if cargar_pdf_dinamico is not None or consultar_combinado is not None:
            try:
                if cargar_pdf_dinamico is not None:
                    resumen_pdf = cargar_pdf_dinamico(ruta_pdf_obj)
                informe, caracteristicas = _ejecutar_ivr(consultar_combinado)
            except Exception as e:
                resultado.errores.append(f"Error en expansión dinámica del PDF ({type(e).__name__}: {e}).")
                return resultado
        else:
            from src.expansion_dinamica import ExpansionError, SesionExpansion
            try:
                with SesionExpansion() as sesion:
                    resumen_pdf = sesion.cargar_pdf(ruta_pdf_obj)
                    informe, caracteristicas = _ejecutar_ivr(sesion.consultar_combinado)
            except ExpansionError as e:
                resultado.errores.append(f"Error en expansión dinámica del PDF ({e}).")
                return resultado
    else:
        informe, caracteristicas = _ejecutar_ivr(None)

    if not informe or not informe.get("ok"):
        motivo = (informe or {}).get("motivo", "informe inválido")
        resultado.errores.append(f"El IVR no encontró evidencias para evaluar la premisa ({motivo}).")
        resultado.informe_ivr = informe or {}
        return resultado

    resultado.informe_ivr = dict(informe)
    resultado.informe_ivr["premisa"] = premisa
    resultado.premisas_destacadas = destacadas
    if ruta_pdf is not None:
        resultado.informe_ivr["expansion_dinamica"] = {
            "ruta_pdf": str(Path(ruta_pdf)),
            "resumen": resumen_pdf,
        }

    # 3. Verificar que se construyó el vector de características para el Random Forest.
    if not caracteristicas:
        resultado.errores.append("No se pudo construir el vector de características del IVR.")
        return resultado

    # 4. Cargar el modelo RF y predecir el veredicto.
    if cargar_modelo is None:
        from src.modelo.rf import cargar as cargar_modelo
    modelo_fallido = False
    try:
        modelo = modelo_previo if modelo_previo is not None else cargar_modelo(modelo_ruta_por_defecto())
    except Exception as e:
        modelo_fallido = True
        resultado.errores.append(
            f"No se pudo cargar el modelo Random Forest ({type(e).__name__}: {e}). "
            "Ejecuta `verificador entrenar` primero."
        )
    if modelo_fallido:
        return resultado

    # 5. Construir el vector fila. Se usan las características guardadas CON el
    #    modelo (no una lista fija): así un modelo antiguo de 16 features y uno
    #    nuevo de 12 funcionan con el mismo código, sin desalinear columnas.
    nombres_modelo = modelo.get("caracteristicas") or []
    if not nombres_modelo:
        from src.modelo.rf import CARACTERISTICAS_SIN_IVR as nombres_modelo
    x_row = [float(caracteristicas.get(nombre, 0.0)) for nombre in nombres_modelo]

    if predecir is None:
        from src.modelo.rf import predecir as predecir
    try:
        pred = predecir(modelo["clf"], modelo["le"], x_row)
    except Exception as e:
        resultado.errores.append(f"Error al predecir el veredicto ({type(e).__name__}: {e}).")
        return resultado

    resultado.ok = True
    resultado.veredicto = pred.get("clase")
    resultado.probabilidad = pred.get("probabilidad")
    resultado.probabilidades = pred.get("probabilidades", {})

    # 6. Ensamble ML + JEV: combina la distribución del Random Forest con la de
    #    Jev (promedio ponderado) para el veredicto más preciso. Si Jev no está
    #    disponible, se conserva el veredicto del RF.
    try:
        if juez_jev is None:
            from src.juez_jev import arbitrar as juez_jev
        arbitraje = juez_jev(
            premisa,
            resultado.veredicto,
            resultado.probabilidad,
            informe.get("evidencias", []),
            probabilidades_rf=resultado.probabilidades,
        )
        resultado.veredicto = arbitraje.get("veredicto", resultado.veredicto)
        resultado.probabilidad = arbitraje.get("confianza", resultado.probabilidad)
        if arbitraje.get("probabilidades"):
            resultado.probabilidades = arbitraje["probabilidades"]
        resultado.jev = arbitraje.get("jev") if isinstance(arbitraje.get("jev"), dict) else arbitraje
        if arbitraje.get("motivo"):
            resultado.informe_ivr["jev_motivo"] = arbitraje["motivo"]
        if arbitraje.get("contribucion"):
            resultado.informe_ivr["jev_contribucion"] = arbitraje["contribucion"]
    except Exception as e:
        # Jev es optativo: si falla, el veredicto del RF queda como está.
        resultado.informe_ivr["jev_motivo"] = f"Jev no pudo arbitrar ({type(e).__name__})."

    return resultado


def modelo_ruta_por_defecto() -> str | Path:
    """Ruta por defecto del modelo RF persistido, anclada a la raíz del proyecto."""
    from config import CONFIG_PATH
    return CONFIG_PATH.parent / "data" / "modelo_rf.joblib"


# ----------------------------------------------------------------------------------------
# Diagnóstico y helpers para la interfaz
# ----------------------------------------------------------------------------------------

def _nivel_label(nivel) -> str:
    try:
        return NIVEL_AUTORIDAD_LABEL.get(float(nivel), f"Nivel {nivel}")
    except (TypeError, ValueError):
        return "Nivel desconocido"


def veredicto_para_interfaz(resultado: ResultadoEvaluacion) -> str:
    """Devuelve la línea de veredicto formateada que mostrará la interfaz."""
    if not resultado.ok or not resultado.veredicto:
        return "Sin veredicto."
    return f"{_etiqueta_veredicto(resultado.veredicto)} — {_mensaje_veredicto(resultado.veredicto)}"
