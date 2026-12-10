"""Servidor HTTP para la extensión de Chrome.

Expone el motor del verificador (orquestador.evaluar_noticia) como una API JSON
para que la extensión de navegador (que no puede ejecutar Python) envíe una URL
o una premisa y reciba el veredicto combinado (Random Forest + JEV).

Endpoints:
    GET  /health   -> estado del servicio (modelo RF cargado, Jev disponible).
    POST /evaluar  -> {url?: str, premisa?: str} -> veredicto combinado JSON.

Arranque:
    .venv/bin/uvicorn src.api.servidor:app --host 127.0.0.1 --port 8000

El arranque usala ruta del proyecto (config.toml se resuelve contra la raíz),
así que debe lanzarse desde la raíz del repo (donde está config.toml).
"""
from __future__ import annotations

from pydantic import BaseModel

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
except ImportError as e:  # pragma: no cover - el server no es parte de los tests unitarios
    raise ImportError("Falta fastapi. Instala con: pip install fastapi uvicorn") from e


class SolicitudEvaluacion(BaseModel):
    """Cuerpo de POST /evaluar: o una URL, o una premisa textual."""
    url: str | None = None
    premisa: str | None = None
    pdf: str | None = None  # ruta opcional a PDF (expansión dinámica)


app = FastAPI(
    title="Verificador de Veracidad — Enfoque Eclesial",
    description="Motor de veredicto (Random Forest + JEV) para la extensión de Chrome.",
    version="0.1.0",
)

# La extensión de Chrome (origen chrome-extension://...) llama desde el navegador,
# así que se permite CORS para cualquier origen. En producción se debe acotar.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Estado del servicio: si puede cargar el modelo RF y si Jev está disponible."""
    estado = {"ok": True, "modelo_rf": True, "jev": False}

    # ¿Modelo RF persistido?
    from src.orquestador import modelo_ruta_por_defecto
    from pathlib import Path
    if not Path(modelo_ruta_por_defecto()).exists():
        estado["modelo_rf"] = False
        estado["ok"] = False
        estado["mensaje"] = "No hay modelo Random Forest entrenado (verificador entrenar)."

    # ¿Jev disponible?
    from src import juez_jev
    estado["jev"] = juez_jev._habilitado()

    return estado


@app.post("/evaluar")
def evaluar(solicitud: SolicitudEvaluacion) -> dict:
    """Evalúa una URL o premisa y devuelve el veredicto combinado (RF + JEV).

    Reproduce el flujo de `evaluar_noticia()` y devuelve un dict JSON plano apto
    para la extensión. Si no hay URL ni premisa, devuelve 422.
    """
    if not solicitud.url and not solicitud.premisa:
        raise HTTPException(status_code=422, detail="Se requiere 'url' o 'premisa'.")

    from src.orquestador import evaluar_noticia

    # Si hay una premisa explícita, se evalúa directa; si hay URL, se descarga.
    if solicitud.premisa:
        resultado = evaluar_noticia(
            url=solicitud.url or "",
            premisa=solicitud.premisa,
            ruta_pdf=solicitud.pdf,
            premisa_modo="cuerpo" if not solicitud.premisa else "titulo",
        )
    else:
        resultado = evaluar_noticia(
            url=solicitud.url,
            ruta_pdf=solicitud.pdf,
        )

    if not resultado.ok:
        return {
            "ok": False,
            "errores": resultado.errores,
        }

    return {
        "ok": True,
        "veredicto": resultado.veredicto,
        "probabilidad": resultado.probabilidad,
        "probabilidades": resultado.probabilidades,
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
                "texto": (ev.get("texto") or "")[:200],
            }
            for ev in (resultado.informe_ivr.get("evidencias") or [])[:5]
        ],
    }
