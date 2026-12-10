"""Tests del servidor HTTP (src/api/servidor.py) para la extensión de Chrome.

Se usa `fastapi.testclient.TestClient` para probar los endpoints SIN levantar un
servidor real ni usar red. El motor (orquestador) se sustituye por un doble para
no depender de Chroma/SBERT/modelo RF reales.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path as _P
from unittest import mock

_RAIZ = _P(__file__).resolve().parents[1]
if _RAIZ not in sys.path:
    sys.path.insert(0, str(_RAIZ))


def _resultado_fake(*args, **kwargs):
    """ResultadoEvaluacion sintético que devuelve el orquestador real."""
    from src.orquestador import ResultadoEvaluacion
    r = ResultadoEvaluacion(
        premisa="El bautismo es necesario",
        url=kwargs.get("url") or "",
        ok=True,
        veredicto="proximo",
        probabilidad=0.8,
        probabilidades={"proximo": 0.8, "distante": 0.15, "no_definido": 0.05},
    )
    r.informe_ivr = {
        "ok": True,
        "jev_motivo": "Ensamble RF+JEV combinado.",
        "jev_contribucion": "ensemble",
        "evidencias": [
            {"cita": "CIC, canon 849", "ivr": 0.85, "nivel_autoridad": 1.0, "texto": "t..."},
        ],
    }
    r.jev = {"disponible": True, "pertenece_alcuerpo": "pertenece", "confianza": 0.9}
    return r


class TestServidorHTTP(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from src.api.servidor import app
        cls.client = TestClient(app)

    def test_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertIn("ok", datos)
        self.assertIn("modelo_rf", datos)
        self.assertIn("jev", datos)

    def test_evaluar_sin_datos_devuelve_422(self):
        resp = self.client.post("/evaluar", json={})
        self.assertEqual(resp.status_code, 422)

    @mock.patch("src.orquestador.evaluar_noticia", side_effect=_resultado_fake)
    def test_evaluar_con_premisa(self, _evaluar_mock):
        resp = self.client.post("/evaluar", json={"premisa": "El bautismo es necesario"})
        self.assertEqual(resp.status_code, 200)
        datos = resp.json()
        self.assertTrue(datos["ok"])
        self.assertEqual(datos["veredicto"], "proximo")
        self.assertIn("probabilidades", datos)
        self.assertIn("jev", datos)
        self.assertEqual(datos["jev_contribucion"], "ensemble")

    @mock.patch("src.orquestador.evaluar_noticia", side_effect=_resultado_fake)
    def test_evaluar_con_url(self, _evaluar_mock):
        resp = self.client.post("/evaluar", json={"url": "https://ejemplo.com/noticia"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
