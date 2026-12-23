"""Tests del servidor HTTP (src/api/servidor.py) para la extensión de Chrome.

Se usa `fastapi.testclient.TestClient` para probar los endpoints SIN levantar un
servidor real ni usar red. El motor (orquestador) se sustituye por un doble para
no depender de Chroma/SBERT/modelo RF reales.
"""
from __future__ import annotations

import sys
import tempfile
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

    def setUp(self):
        # Base temporal: /evaluar registra telemetría y no debe ensuciar la real.
        from src.admin import basedatos
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        parche = mock.patch.object(basedatos, "ruta_db", return_value=_P(tmp.name) / "admin.db")
        parche.start()
        self.addCleanup(parche.stop)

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

    @mock.patch("src.orquestador.evaluar_noticia", side_effect=_resultado_fake)
    def test_evaluar_ignora_rutas_pdf_del_cliente(self, evaluar_mock):
        self.client.post("/evaluar", json={"premisa": "bautismo", "pdf": "/etc/passwd"})
        self.assertIsNone(evaluar_mock.call_args.kwargs.get("ruta_pdf"))

    @mock.patch("src.orquestador.evaluar_noticia", side_effect=_resultado_fake)
    def test_evaluar_limpia_surrogates(self, evaluar_mock):
        resp = self.client.post("/evaluar", content=b'{"premisa": "bautismo \\ud800"}',
                                headers={"Content-Type": "application/json"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(evaluar_mock.call_args.kwargs["premisa"], "bautismo ")

    @mock.patch("src.orquestador.evaluar_noticia", side_effect=_resultado_fake)
    def test_evaluar_url_no_web(self, evaluar_mock):
        resp = self.client.post("/evaluar", json={"url": "chrome://extensions"})
        self.assertFalse(resp.json()["ok"])
        evaluar_mock.assert_not_called()

    def test_evaluar_devuelve_fragmentos(self):
        def con_fragmentos(*args, **kwargs):
            self.assertTrue(kwargs["con_premisas_destacadas"])
            r = _resultado_fake(*args, **kwargs)
            r.informe_ivr["n_ventanas"] = 4
            r.premisas_destacadas = [{
                "indice": 2, "texto": "El bautismo…", "ivr": 0.61,
                "veredicto": "proximo", "probabilidad": 0.7,
                "evidencias": [{"cita": "CIC, canon 849", "ivr": 0.61,
                                "url_origen": None, "texto": "x" * 900}],
            }]
            return r

        with mock.patch("src.orquestador.evaluar_noticia", side_effect=con_fragmentos):
            datos = self.client.post("/evaluar", json={"url": "https://ejemplo.com/n"}).json()
        self.assertEqual(datos["n_fragmentos"], 4)
        fragmento = datos["fragmentos"][0]
        self.assertEqual((fragmento["numero"], fragmento["veredicto"]), (3, "proximo"))
        self.assertEqual(len(fragmento["evidencias"][0]["texto"]), 400)

    @mock.patch("src.orquestador.evaluar_noticia", side_effect=_resultado_fake)
    def test_evaluar_sin_fragmentos_destacados(self, _evaluar_mock):
        datos = self.client.post("/evaluar", json={"premisa": "bautismo"}).json()
        self.assertEqual((datos["n_fragmentos"], datos["fragmentos"]), (1, []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
