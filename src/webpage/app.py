"""Aplicación FastAPI: versión web de `ejecutar_chat()` (src/cli/chat.py).

Flujo de un mensaje (HTMX):

  1. POST /mensaje   → devuelve al instante la burbuja del usuario y, si es una
                       consulta, un marcador "Evaluando…" con `hx-trigger="load"`.
  2. POST /evaluar/… → el marcador se reemplaza por el informe del veredicto.

Los comandos `/ayuda`, `/historial`, `/modelo`, `/pdf off` y `/salir` funcionan
igual que en la terminal. `/pdf RUTA` se sustituye por la subida de archivo.

Este módulo no calcula nada: la evaluación la hace `SesionChat.evaluar()`, que
delega en `src/orquestador.py`, exactamente como en el chat de terminal.
"""
from __future__ import annotations

import secrets
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.cli.chat import PREFIJOS_URL, _info_modelo
from src.cli.ui import ESTILO_VEREDICTO, NIVEL_AUTORIDAD_LABEL, SENTENCIAS

from .sesiones import AlmacenSesiones, SesionWeb

DIR_BASE = Path(__file__).resolve().parent
COOKIE_SESION = "verificador_sesion"
MAX_EVIDENCIAS = 8
MAX_PDF_BYTES = 50 * 1024 * 1024

# El RAG (Chroma + sentence-transformers) y el RF se comparten entre sesiones;
# se serializan las evaluaciones para no depender de su seguridad entre hilos.
_LOCK_EVALUACION = threading.Lock()

# Clases de Tailwind por veredicto (mismos colores que el CLI: verde / ámbar / azul).
TONO_VEREDICTO = {
    "proximo": "emerald",
    "distante": "amber",
    "no_definido": "sky",
}


@lru_cache(maxsize=1)
def info_modelo() -> dict:
    """Información del RF persistido (se lee una sola vez por proceso)."""
    return _info_modelo()


# ----------------------------------------------------------------------------------------
# Presentación del resultado (equivalente web de ui.mostrar_resultado)
# ----------------------------------------------------------------------------------------

def _nivel(valor) -> str:
    try:
        return NIVEL_AUTORIDAD_LABEL.get(round(float(valor), 2), f"Nivel {valor}")
    except (TypeError, ValueError):
        return "—"


def vista_resultado(resultado, consulta: str) -> dict:
    """Convierte un `ResultadoEvaluacion` en un dict listo para la plantilla."""
    es_url = consulta.lower().startswith(PREFIJOS_URL)
    if not resultado.ok:
        return {
            "ok": False,
            "errores": resultado.errores or ["No se pudo completar la evaluación."],
            "url": consulta if es_url else None,
        }

    clase = resultado.veredicto or "no_definido"
    _, icono, etiqueta = ESTILO_VEREDICTO.get(clase, ("white", "?", clase.upper()))
    informe = resultado.informe_ivr or {}

    probabilidades = sorted(
        (resultado.probabilidades or {}).items(), key=lambda kv: kv[1], reverse=True
    )
    evidencias = [
        {
            "ivr": max(0.0, min(1.0, float(ev.get("ivr") or 0.0))),
            "cita": ev.get("cita") or "—",
            "nivel": _nivel(ev.get("nivel_autoridad")),
            "origen": "PDF" if ev.get("origen") == "expansion_dinamica" else "corpus",
        }
        for ev in (informe.get("evidencias") or [])
    ]

    exp = informe.get("expansion_dinamica") or {}
    pdf = None
    if exp.get("resumen") is not None:
        r_pdf = exp["resumen"]
        pdf = {
            "nombre": getattr(r_pdf, "nombre", None) or exp.get("ruta_pdf"),
            "fragmentos": getattr(r_pdf, "fragmentos", "?"),
        }

    premisa = resultado.premisa or ""
    return {
        "ok": True,
        "clase": clase,
        "tono": TONO_VEREDICTO.get(clase, "stone"),
        "icono": icono,
        "etiqueta": etiqueta,
        "sentencia": SENTENCIAS.get(clase, "Veredicto no reconocido."),
        "probabilidad": resultado.probabilidad,
        "probabilidades": [
            {"clase": c, "p": p, "tono": TONO_VEREDICTO.get(c, "stone")} for c, p in probabilidades
        ],
        "url": consulta if es_url else None,
        "titular": resultado.titular_sugerido,
        "premisa": premisa,
        "premisa_corta": premisa if len(premisa) <= 280 else premisa[:277] + "…",
        "pdf": pdf,
        "tiene_informe": bool(informe.get("ok")),
        "n_evidencias": informe.get("n_evidencias", 0),
        "ivr_max": informe.get("ivr_max", 0.0),
        "ivr_medio": informe.get("ivr_medio", 0.0),
        "ivr_min": informe.get("ivr_min", 0.0),
        "conceptos": list((informe.get("conceptos_premisa") or {}).keys()),
        "evidencias": evidencias[:MAX_EVIDENCIAS],
        "evidencias_extra": max(0, len(evidencias) - MAX_EVIDENCIAS),
    }


# ----------------------------------------------------------------------------------------
# Aplicación
# ----------------------------------------------------------------------------------------

def crear_app() -> FastAPI:
    almacen = AlmacenSesiones()

    @asynccontextmanager
    async def ciclo_vida(_app: FastAPI):
        yield
        almacen.cerrar_todas()

    app = FastAPI(title="Verificador de Veracidad", lifespan=ciclo_vida, docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=DIR_BASE / "static"), name="static")
    plantillas = Jinja2Templates(directory=DIR_BASE / "templates")
    app.state.almacen = almacen

    # -- utilidades ------------------------------------------------------------

    def sesion_de(request: Request) -> SesionWeb:
        return almacen.obtener(request.cookies.get(COOKIE_SESION))

    def render(request: Request, sesion: SesionWeb, plantilla: str, **ctx) -> HTMLResponse:
        respuesta = plantillas.TemplateResponse(
            request, plantilla, {"sesion": sesion, "modelo": info_modelo(), **ctx}
        )
        _poner_cookie(respuesta, sesion)
        return respuesta

    def _poner_cookie(respuesta: Response, sesion: SesionWeb) -> None:
        respuesta.set_cookie(COOKIE_SESION, sesion.id, httponly=True, samesite="lax")

    # -- páginas ---------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def inicio(request: Request):
        return render(request, sesion_de(request), "index.html")

    @app.post("/mensaje", response_class=HTMLResponse)
    def mensaje(request: Request, texto: str = Form("")):
        sesion = sesion_de(request)
        linea = texto.strip()
        if not linea:
            return Response(status_code=204)

        if linea.startswith("/"):
            return _comando(request, sesion, linea)

        pid = secrets.token_hex(8)
        sesion.pendientes[pid] = linea
        return render(request, sesion, "parciales/consulta.html", texto=linea, pid=pid)

    @app.post("/evaluar/{pid}", response_class=HTMLResponse)
    def evaluar(request: Request, pid: str):
        sesion = sesion_de(request)
        consulta = sesion.pendientes.pop(pid, None)
        if consulta is None:
            return render(request, sesion, "parciales/sistema.html", tono="rose",
                          mensaje="La consulta ya no está disponible (¿se reinició la sesión?).")
        try:
            with _LOCK_EVALUACION:
                resultado = sesion.chat.evaluar(consulta)
        except Exception as e:      # el CLI dejaría caer la excepción; la web la muestra
            return render(request, sesion, "parciales/resultado.html",
                          r={"ok": False, "errores": [f"{type(e).__name__}: {e}"], "url": None})
        sesion.chat.registrar(consulta, resultado)
        return render(request, sesion, "parciales/resultado.html", r=vista_resultado(resultado, consulta))

    # -- PDF (expansión dinámica) ------------------------------------------------

    @app.post("/pdf", response_class=HTMLResponse)
    def subir_pdf(request: Request, archivo: UploadFile = File(...)):
        sesion = sesion_de(request)
        nombre = Path(archivo.filename or "documento.pdf").name or "documento.pdf"
        contenido = archivo.file.read(MAX_PDF_BYTES + 1)
        if len(contenido) > MAX_PDF_BYTES:
            return render(request, sesion, "parciales/pdf_cargado.html", error="El PDF supera los 50 MB.")
        if not contenido.startswith(b"%PDF"):
            return render(request, sesion, "parciales/pdf_cargado.html", error="El archivo no parece un PDF.")

        ruta = sesion.dir_tmp() / nombre
        ruta.write_bytes(contenido)
        try:
            with _LOCK_EVALUACION:
                resumen = sesion.chat.cargar_pdf(ruta)
        except Exception as e:
            ruta.unlink(missing_ok=True)
            return render(request, sesion, "parciales/pdf_cargado.html", error=str(e))
        sesion.nombre_pdf = nombre
        return render(request, sesion, "parciales/pdf_cargado.html", resumen=resumen,
                      nivel=_nivel(resumen.nivel_autoridad))

    @app.post("/pdf/quitar", response_class=HTMLResponse)
    def quitar_pdf(request: Request):
        sesion = sesion_de(request)
        _descargar_pdf(sesion)
        return render(request, sesion, "parciales/sistema.html", mensaje="PDF descargado de la sesión.",
                      actualizar_pdf=True)

    @app.post("/reiniciar")
    def reiniciar(request: Request):
        sesion = almacen.reiniciar(request.cookies.get(COOKIE_SESION))
        respuesta = Response(status_code=204, headers={"HX-Redirect": "/"})
        _poner_cookie(respuesta, sesion)
        return respuesta

    # -- comandos ----------------------------------------------------------------

    def _comando(request: Request, sesion: SesionWeb, linea: str) -> HTMLResponse | Response:
        partes = linea.split(maxsplit=1)
        comando = partes[0].lower()
        argumento = partes[1].strip() if len(partes) > 1 else ""
        ctx = {"texto": linea}

        if comando in ("/salir", "/exit", "/quit", "/reiniciar"):
            return reiniciar(request)
        if comando == "/ayuda":
            return render(request, sesion, "parciales/ayuda.html", **ctx)
        if comando == "/historial":
            return render(request, sesion, "parciales/historial.html", tonos=TONO_VEREDICTO, **ctx)
        if comando == "/modelo":
            return render(request, sesion, "parciales/modelo.html", **ctx)
        if comando == "/pdf":
            if argumento.lower() in ("off", "ninguno", "quitar"):
                _descargar_pdf(sesion)
                return render(request, sesion, "parciales/sistema.html",
                              mensaje="PDF descargado de la sesión.", actualizar_pdf=True, **ctx)
            if argumento:
                mensaje = "En la web el PDF se sube con el botón 📎 junto al cuadro de texto."
            elif sesion.nombre_pdf:
                mensaje = f"PDF en sesión: {sesion.nombre_pdf}"
            else:
                mensaje = "No hay PDF cargado. Súbelo con el botón 📎 · /pdf off para quitarlo."
            return render(request, sesion, "parciales/sistema.html", mensaje=mensaje, **ctx)
        return render(request, sesion, "parciales/sistema.html", tono="rose",
                      mensaje=f"Comando desconocido: {comando}. Prueba /ayuda", **ctx)

    def _descargar_pdf(sesion: SesionWeb) -> None:
        sesion.chat.descargar_pdf()
        sesion.nombre_pdf = None

    return app


app = crear_app()
