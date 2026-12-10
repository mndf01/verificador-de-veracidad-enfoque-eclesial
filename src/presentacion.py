"""Presentación gráfica del veredicto (estrellas + etiqueta).

Traduce las 3 clases del sistema a una lectura visual de 1 a 5 estrellas que
cualquier usuario no técnico entiende de un vistazo.

IMPORTANTE (honestidad de la señal): las estrellas miden **respaldo en el
corpus**, no verdad absoluta. Por eso:
  * `proximo`    -> 4 o 5 estrellas (el corpus respalda el contenido)
  * `distante`   -> 2 o 3 estrellas (el corpus no lo respalda)
  * `no_definido`-> 1 estrella      (el corpus no cubre el tema)

La confianza ajusta dentro del rango, nunca cambia de clase. La regla vive SOLO
aquí: la API la expone (`estrellas`, `etiqueta_respaldo`) y las interfaces
(CLI, extensión) se limitan a pintarla.
"""
from __future__ import annotations

ESTRELLAS_MAX = 5

# (mínimo, máximo) estrellas por clase.
_RANGO = {"proximo": (4, 5), "distante": (2, 3), "no_definido": (1, 1)}

# Umbral de confianza para tomar el máximo del rango.
_UMBRAL_ALTO = {"proximo": 0.80, "distante": 0.65}

_ETIQUETA = {
    "proximo": "Respaldo alto en el corpus",
    "distante": "Respaldo bajo en el corpus",
    "no_definido": "Sin base en el corpus",
}


def estrellas(clase: str | None, confianza: float | None = None) -> int:
    """Estrellas (1..5) para una clase y su confianza.

    :param clase: "proximo" | "distante" | "no_definido".
    :param confianza: probabilidad de la clase ganadora (0..1), opcional.
    :return: entero 1..5. Clase desconocida -> 1.
    """
    clase = (clase or "").strip().lower()
    if clase not in _RANGO:
        return 1
    minimo, maximo = _RANGO[clase]
    try:
        conf = float(confianza)
    except (TypeError, ValueError):
        return minimo
    if conf >= _UMBRAL_ALTO.get(clase, 1.01):
        return maximo
    return minimo


def etiqueta_respaldo(clase: str | None) -> str:
    """Etiqueta corta en español para acompañar las estrellas."""
    return _ETIQUETA.get((clase or "").strip().lower(), "Sin clasificar")


def barra_estrellas(n: int, maximo: int = ESTRELLAS_MAX) -> str:
    """'★★★★☆' para texto plano / consola."""
    n = max(0, min(int(n), maximo))
    return "★" * n + "☆" * (maximo - n)


def resumen_grafico(clase: str | None, confianza: float | None = None) -> dict:
    """Bloque listo para serializar en la API y pintar en la interfaz."""
    n = estrellas(clase, confianza)
    return {
        "estrellas": n,
        "estrellas_max": ESTRELLAS_MAX,
        "estrellas_texto": barra_estrellas(n),
        "etiqueta_respaldo": etiqueta_respaldo(clase),
    }
