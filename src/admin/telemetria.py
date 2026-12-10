"""Telemetría de uso: registro de evaluaciones y estadísticas agregadas.

Pensada para usuarios no técnicos: totales, distribución de veredictos, uso por
día, tiempos y salud del servicio. Se alimenta desde el endpoint `/evaluar`.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from . import basedatos


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat()


def registrar(veredicto: str | None, probabilidad: float | None, fuente: str,
              jev_activo: bool, duracion_ms: int, ok: bool = True) -> None:
    """Registra una evaluación. Nunca lanza: la telemetría no debe romper la API."""
    try:
        basedatos.init_db()
        with basedatos.conexion() as con:
            con.execute(
                "INSERT INTO telemetria (ts, veredicto, probabilidad, fuente, jev_activo, duracion_ms, ok) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (_ahora(), veredicto, probabilidad, fuente, 1 if jev_activo else 0,
                 int(duracion_ms), 1 if ok else 0),
            )
    except Exception:
        pass


def estadisticas(dias: int = 30) -> dict:
    """Resumen para el panel: totales, veredictos, serie diaria y salud."""
    basedatos.init_db()
    desde = (datetime.now(timezone.utc) - timedelta(days=dias)).isoformat()
    with basedatos.conexion() as con:
        total = con.execute("SELECT COUNT(*) n FROM telemetria").fetchone()["n"]
        recientes = con.execute(
            "SELECT COUNT(*) n FROM telemetria WHERE ts >= ?", (desde,)
        ).fetchone()["n"]
        errores = con.execute("SELECT COUNT(*) n FROM telemetria WHERE ok = 0").fetchone()["n"]
        por_veredicto = [
            {"veredicto": f["veredicto"] or "—", "n": f["n"]}
            for f in con.execute(
                "SELECT veredicto, COUNT(*) n FROM telemetria GROUP BY veredicto ORDER BY n DESC"
            ).fetchall()
        ]
        series = [
            {"fecha": f["dia"], "n": f["n"]}
            for f in con.execute(
                "SELECT substr(ts, 1, 10) AS dia, COUNT(*) n FROM telemetria "
                "WHERE ts >= ? GROUP BY dia ORDER BY dia", (desde,)
            ).fetchall()
        ]
        tiempos = con.execute(
            "SELECT AVG(duracion_ms) media, MAX(duracion_ms) maximo FROM telemetria WHERE ok = 1"
        ).fetchone()
        con_jev = con.execute("SELECT COUNT(*) n FROM telemetria WHERE jev_activo = 1").fetchone()["n"]
        docs = con.execute("SELECT COUNT(*) n, COALESCE(SUM(fragmentos),0) frag FROM documentos").fetchone()

    return {
        "total_evaluaciones": total,
        "evaluaciones_periodo": recientes,
        "periodo_dias": dias,
        "errores": errores,
        "tasa_error": round(errores / total, 4) if total else 0.0,
        "por_veredicto": por_veredicto,
        "serie_diaria": series,
        "duracion_media_ms": round(tiempos["media"] or 0, 1),
        "duracion_maxima_ms": tiempos["maximo"] or 0,
        "evaluaciones_con_jev": con_jev,
        "documentos_admin": docs["n"],
        "fragmentos_admin": docs["frag"],
    }


def ultimas(limite: int = 20) -> list[dict]:
    """Últimas evaluaciones registradas (para la tabla del panel)."""
    basedatos.init_db()
    with basedatos.conexion() as con:
        filas = con.execute(
            "SELECT ts, veredicto, probabilidad, fuente, jev_activo, duracion_ms, ok "
            "FROM telemetria ORDER BY id DESC LIMIT ?", (int(limite),)
        ).fetchall()
    return [dict(f) for f in filas]
