"""Servidor HTTP del verificador: API pública + panel de administración.

Endpoints públicos (los consume la extensión de Chrome):
    GET  /health                 -> estado (modelo RF, JEV, corpus admin).
    POST /evaluar                -> {url|premisa} -> veredicto combinado (RF + JEV).

Autenticación (todos los usuarios son administradores):
    POST /auth/register          -> alta (el primero es libre; luego requiere token).
    POST /auth/login             -> {usuario, password} -> token.
    POST /auth/logout            -> cierra la sesión.
    GET  /auth/me                -> usuario de la sesión.

Administración (requieren token):
    GET    /admin/documentos             -> lista documentos del corpus admin.
    POST   /admin/documentos/pdf         -> sube un PDF con texto (multipart).
    POST   /admin/documentos/url         -> agrega una URL o un crawl de índice.
    DELETE /admin/documentos/{doc_id}    -> elimina del índice y del registro.
    GET    /admin/config                 -> configuración runtime (toggle JEV).
    POST   /admin/config                 -> cambia el toggle de JEV.
    GET    /admin/telemetria             -> estadísticas de uso + últimas evaluaciones.
    GET    /admin/usuarios               -> lista de administradores.

Panel web en `/panel` (HTML+JS servido por el mismo servidor).

Arranque:
    uvicorn src.api.servidor:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.admin import auth, basedatos, config_runtime, documentos, telemetria

ESTATICOS = Path(__file__).resolve().parent / "static"


# ----------------------------------------------------------------------------------------
# Modelos de entrada
# ----------------------------------------------------------------------------------------

class SolicitudEvaluacion(BaseModel):
    url: str | None = None
    premisa: str | None = None


class Credenciales(BaseModel):
    usuario: str
    password: str


class AltaUrl(BaseModel):
    url: str
    nivel_autoridad: float = 0.33
    categoria: str | None = None
    modo: str = "url"          # "url" (una página) o "crawl" (índice)
    max_paginas: int = 10


class CambioConfig(BaseModel):
    jev_habilitado: bool


# ----------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------

app = FastAPI(
    title="Verificador de Veracidad — Enfoque Eclesial",
    description="API del motor (Random Forest + JEV) y panel de administración.",
    version="1.0.0",
)

# CORS: la extensión de Chrome llama desde el navegador y el panel se sirve desde
# este mismo host. En producción se acota con la variable `VV_CORS_ORIGINS`
# (lista separada por comas); por defecto `*` para facilitar el primer despliegue.
import os as _os
_origenes = _os.environ.get("VV_CORS_ORIGINS", "*").strip()
_allow_origins = ["*"] if _origenes in ("", "*") else [o.strip() for o in _origenes.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


def requiere_admin(authorization: str | None = Header(default=None)) -> dict:
    """Dependencia: exige un token de sesión válido."""
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    usuario = auth.usuario_de_token(token)
    if not usuario:
        raise HTTPException(status_code=401, detail="No autenticado.")
    return usuario


# ----------------------------------------------------------------------------------------
# Público
# ----------------------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    """Estado del servicio para la extensión y el despliegue."""
    from src.orquestador import modelo_ruta_por_defecto
    from src import juez_jev
    from src.admin import corpus_admin

    modelo_ok = Path(modelo_ruta_por_defecto()).exists()
    return {
        "ok": modelo_ok,
        "modelo_rf": modelo_ok,
        "jev": juez_jev._habilitado(),
        "corpus_admin_fragmentos": corpus_admin.contar(),
        "version": "1.0.0",
    }


@app.post("/evaluar")
def evaluar(solicitud: SolicitudEvaluacion) -> dict:
    """Evalúa una URL o premisa y devuelve el veredicto combinado (RF + JEV)."""
    if not solicitud.url and not solicitud.premisa:
        raise HTTPException(status_code=422, detail="Se requiere 'url' o 'premisa'.")
    if not solicitud.premisa and not solicitud.url.strip().lower().startswith(("http://", "https://")):
        return {"ok": False, "errores": ["Esta página no se puede verificar: abrí una noticia web (http o https)."]}

    # Los surrogates sueltos (emoji cortado al copiar) no son UTF-8 válido y rompen el tokenizador.
    premisa = (solicitud.premisa or "").encode("utf-8", "ignore").decode("utf-8")

    from src import juez_jev
    from src.orquestador import evaluar_noticia

    inicio = time.perf_counter()
    fuente = "premisa" if solicitud.premisa else "url"
    try:
        if solicitud.premisa:
            resultado = evaluar_noticia(
                url=solicitud.url or "",
                premisa=premisa,
                con_premisas_destacadas=True,
            )
        else:
            resultado = evaluar_noticia(url=solicitud.url, con_premisas_destacadas=True)
    except Exception as e:
        telemetria.registrar(None, None, fuente, juez_jev._habilitado(),
                             int((time.perf_counter() - inicio) * 1000), ok=False)
        raise HTTPException(status_code=500, detail=f"Error al evaluar: {type(e).__name__}")

    duracion_ms = int((time.perf_counter() - inicio) * 1000)
    telemetria.registrar(
        resultado.veredicto if resultado.ok else None,
        resultado.probabilidad if resultado.ok else None,
        fuente, juez_jev._habilitado(), duracion_ms, ok=resultado.ok,
    )

    if not resultado.ok:
        return {"ok": False, "errores": resultado.errores}

    from src.presentacion import resumen_grafico

    return {
        "ok": True,
        "veredicto": resultado.veredicto,
        "probabilidad": resultado.probabilidad,
        "probabilidades": resultado.probabilidades,
        **resumen_grafico(resultado.veredicto, resultado.probabilidad),
        "premisa": resultado.premisa,
        "titular_sugerido": resultado.titular_sugerido,
        "jev": resultado.jev,
        "jev_motivo": resultado.informe_ivr.get("jev_motivo"),
        "jev_contribucion": resultado.informe_ivr.get("jev_contribucion"),
        "evidencias": [
            {
                "cita": ev.get("cita"),
                "ivr": ev.get("ivr"),
                "nivel_autoridad": ev.get("nivel_autoridad"),
                "origen": ev.get("origen", "corpus_base"),
                "texto": (ev.get("texto") or "")[:200],
            }
            for ev in (resultado.informe_ivr.get("evidencias") or [])[:5]
        ],
        # Partes de la noticia que coinciden con el corpus. Su veredicto es solo del
        # Random Forest: JEV arbitra únicamente el veredicto global.
        "n_fragmentos": resultado.informe_ivr.get("n_ventanas") or 1,
        "fragmentos": [_fragmento_para_api(p) for p in resultado.premisas_destacadas],
    }


def _fragmento_para_api(p: dict) -> dict:
    """Reduce una premisa destacada del orquestador a lo que muestra la extensión."""
    return {
        "numero": p["indice"] + 1,
        "texto": p["texto"],
        "ivr": p["ivr"],
        "veredicto": p["veredicto"],
        "probabilidad": p["probabilidad"],
        "evidencias": [
            {
                "cita": ev["cita"],
                "ivr": ev["ivr"],
                "url": ev["url_origen"],
                "texto": ev["texto"][:400],
            }
            for ev in p["evidencias"]
        ],
    }


# ----------------------------------------------------------------------------------------
# Autenticación
# ----------------------------------------------------------------------------------------

@app.post("/auth/register")
def register(credenciales: Credenciales,
             authorization: str | None = Header(default=None)) -> dict:
    """Alta de administrador. El primer usuario del sistema se crea sin token."""
    primer_usuario = not basedatos.hay_usuarios()
    if not primer_usuario and _opcional(authorization) is None:
        raise HTTPException(status_code=403, detail="Solo un administrador puede crear usuarios.")
    try:
        creado = auth.crear_usuario(credenciales.usuario, credenciales.password)
    except auth.ErrorAuth as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "usuario": creado, "primer_usuario": primer_usuario}


def _opcional(authorization: str | None) -> dict | None:
    token = ""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    return auth.usuario_de_token(token)


@app.post("/auth/login")
def login(credenciales: Credenciales) -> dict:
    try:
        usuario = auth.verificar_credenciales(credenciales.usuario, credenciales.password)
    except auth.ErrorAuth as e:
        raise HTTPException(status_code=401, detail=str(e))
    token = auth.abrir_sesion(usuario["id"])
    return {"ok": True, "token": token, "usuario": usuario}


@app.post("/auth/logout")
def logout(authorization: str | None = Header(default=None)) -> dict:
    if authorization and authorization.lower().startswith("bearer "):
        auth.cerrar_sesion(authorization[7:].strip())
    return {"ok": True}


@app.get("/auth/me")
def me(usuario: dict = Depends(requiere_admin)) -> dict:
    return {"ok": True, "usuario": usuario}


# ----------------------------------------------------------------------------------------
# Administración: documentos
# ----------------------------------------------------------------------------------------

@app.get("/admin/documentos")
def listar_documentos(usuario: dict = Depends(requiere_admin)) -> dict:
    return {"ok": True, "documentos": documentos.listar()}


@app.post("/admin/documentos/pdf")
async def subir_pdf(archivo: UploadFile = File(...),
                    nivel_autoridad: float = Form(0.33),
                    categoria: str = Form(""),
                    usuario: dict = Depends(requiere_admin)) -> dict:
    datos = await archivo.read()
    if not datos:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    try:
        doc = documentos.alta_pdf(datos, archivo.filename or "documento.pdf",
                                  nivel_autoridad, categoria or None, usuario["usuario"])
    except documentos.ErrorDocumento as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": doc.get("estado") == "ok", "documento": doc}


@app.post("/admin/documentos/url")
def agregar_url(alta: AltaUrl, usuario: dict = Depends(requiere_admin)) -> dict:
    try:
        filas = documentos.alta_url(alta.url, alta.nivel_autoridad, alta.categoria,
                                   usuario["usuario"], modo=alta.modo,
                                   max_paginas=alta.max_paginas)
    except documentos.ErrorDocumento as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": all(f.get("estado") == "ok" for f in filas), "documentos": filas}


@app.delete("/admin/documentos/{doc_id}")
def eliminar_documento(doc_id: int, usuario: dict = Depends(requiere_admin)) -> dict:
    if not documentos.eliminar(doc_id):
        raise HTTPException(status_code=404, detail="Documento no encontrado.")
    return {"ok": True}


# ----------------------------------------------------------------------------------------
# Administración: configuración y telemetría
# ----------------------------------------------------------------------------------------

@app.get("/admin/config")
def obtener_config(usuario: dict = Depends(requiere_admin)) -> dict:
    return {"ok": True, "config": config_runtime.config_actual()}


@app.post("/admin/config")
def cambiar_config(cambio: CambioConfig, usuario: dict = Depends(requiere_admin)) -> dict:
    config_runtime.fijar_jev(cambio.jev_habilitado)
    return {"ok": True, "config": config_runtime.config_actual()}


@app.get("/admin/telemetria")
def obtener_telemetria(dias: int = 30, usuario: dict = Depends(requiere_admin)) -> dict:
    return {
        "ok": True,
        "estadisticas": telemetria.estadisticas(dias=max(1, min(dias, 365))),
        "ultimas": telemetria.ultimas(20),
    }


@app.get("/admin/usuarios")
def listar_usuarios(usuario: dict = Depends(requiere_admin)) -> dict:
    return {"ok": True, "usuarios": auth.listar_usuarios()}


# ----------------------------------------------------------------------------------------
# Panel web
# ----------------------------------------------------------------------------------------

@app.get("/")
def raiz():
    return RedirectResponse(url="/panel/")


if ESTATICOS.is_dir():
    app.mount("/panel", StaticFiles(directory=str(ESTATICOS), html=True), name="panel")
