"""Tests de la presentación gráfica del veredicto (estrellas)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path as _P

_RAIZ = _P(__file__).resolve().parents[1]
if _RAIZ not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from src import presentacion  # noqa: E402


class TestEstrellas(unittest.TestCase):

    def test_proximo_alto_da_5(self):
        self.assertEqual(presentacion.estrellas("proximo", 0.85), 5)

    def test_proximo_bajo_da_4(self):
        self.assertEqual(presentacion.estrellas("proximo", 0.55), 4)

    def test_distante_alto_da_3(self):
        self.assertEqual(presentacion.estrellas("distante", 0.70), 3)

    def test_distante_bajo_da_2(self):
        self.assertEqual(presentacion.estrellas("distante", 0.50), 2)

    def test_no_definido_da_1(self):
        self.assertEqual(presentacion.estrellas("no_definido", 0.99), 1)

    def test_clase_desconocida(self):
        self.assertEqual(presentacion.estrellas(None, None), 1)
        self.assertEqual(presentacion.estrellas("otra", 0.9), 1)

    def test_sin_confianza_usa_minimo(self):
        self.assertEqual(presentacion.estrellas("proximo", None), 4)

    def test_rango_valido_siempre(self):
        for clase in ("proximo", "distante", "no_definido"):
            for conf in (0.0, 0.5, 0.9, 1.0):
                n = presentacion.estrellas(clase, conf)
                self.assertGreaterEqual(n, 1)
                self.assertLessEqual(n, presentacion.ESTRELLAS_MAX)

    def test_barra_texto(self):
        self.assertEqual(presentacion.barra_estrellas(3), "★★★☆☆")
        self.assertEqual(presentacion.barra_estrellas(5), "★★★★★")
        self.assertEqual(presentacion.barra_estrellas(0), "☆☆☆☆☆")

    def test_etiquetas(self):
        self.assertIn("alto", presentacion.etiqueta_respaldo("proximo"))
        self.assertIn("bajo", presentacion.etiqueta_respaldo("distante"))
        self.assertIn("Sin base", presentacion.etiqueta_respaldo("no_definido"))

    def test_resumen_grafico(self):
        r = presentacion.resumen_grafico("proximo", 0.9)
        self.assertEqual(r["estrellas"], 5)
        self.assertEqual(r["estrellas_max"], 5)
        self.assertEqual(r["estrellas_texto"], "★★★★★")
        self.assertIn("alto", r["etiqueta_respaldo"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
