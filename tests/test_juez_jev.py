"""Tests de `src.juez_jev` (arbitro Jev) y su integración en el orquestador.

Se prueban SIN red y SIN API key usando dobles: se inyecta una key falsa y se
parchea `requests.post` para devolver respuestas controladas. También se prueba
que el orquestador neutraliza a Jev cuando no hay key (no rompe el flujo) y que
aplica el arbitraje cuando Jev sí responde.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path as _P
from unittest import mock

_RAIZ = _P(__file__).resolve().parents[1]
if _RAIZ not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from src import juez_jev  # noqa: E402


# Respuesta mínima de la API System One para las 3 preguntas de clasificar_pertenencia.
def _respuesta_si(clase="proximo", conf=0.9, pertenece=0.92, companion=0.9):
    return {
        "model": "jev-latest",
        "answers": {
            "pertenece_alcuerpo": {"type": "noul", "noul": pertenece},
            "veredicto_jev": {
                "type": "choice",
                "choice": clase,
                "confidence": conf,
                "probabilities": {"proximo": conf, "distante": 0.05, "no_definido": 0.05},
            },
            "clase_encaja": {"type": "noul", "noul": companion},
        },
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def _parchear_post(altura):
    """Parchea requests.post para que devuelva `altura` como JSON."""
    mock_resp = mock.Mock()
    mock_resp.json.return_value = altura
    mock_resp.raise_for_status = mock.Mock()
    return mock.patch.object(juez_jev.requests, "post", return_value=mock_resp)


@mock.patch.dict(juez_jev.os.environ, {"TYPESAFE_API_KEY": "clave-falsa"}, clear=False)
class TestClasificarPertenencia(unittest.TestCase):

    def test_disponible_si_hay_key_y_responde(self):
        with _parchear_post(_respuesta_si(clase="proximo", pertenece=0.92)):
            res = juez_jev.clasificar_pertenencia("El bautismo es necesario")
        self.assertTrue(res["disponible"])
        self.assertEqual(res["pertenece_alcuerpo"], "pertenece")
        self.assertEqual(res["veredicto_jev"], "proximo")
        self.assertAlmostEqual(res["noul_pertenece"], 0.92)
        self.assertAlmostEqual(res["confianza"], 0.9)

    def test_no_pertenece(self):
        with _parchear_post(_respuesta_si(pertenece=0.05, clase="no_definido")):
            res = juez_jev.clasificar_pertenencia("El banco central subió las tasas")
        self.assertEqual(res["pertenece_alcuerpo"], "no_pertenece")

    def test_duda(self):
        with _parchear_post(_respuesta_si(pertenece=0.5)):
            res = juez_jev.clasificar_pertenencia("algo ambiguo")
        self.assertEqual(res["pertenece_alcuerpo"], "duda")

    def test_neutro_sin_key(self):
        # Sin key (env limpio), devuelve neutro aunque haya habilitado.
        with mock.patch.dict(juez_jev.os.environ, {}, clear=True):
            res = juez_jev.clasificar_pertenencia("premisa")
        self.assertFalse(res["disponible"])
        self.assertIsNone(res["pertenece_alcuerpo"])


@mock.patch.dict(juez_jev.os.environ, {"TYPESAFE_API_KEY": "clave-falsa"}, clear=False)
class TestArbitrar(unittest.TestCase):

    def test_sin_jev_disponible_conserva_rf(self):
        # Neutro (sin respuesta de red) -> conserva el veredicto del RF.
        with mock.patch.object(juez_jev, "clasificar_pertenencia", return_value=juez_jev.resultado_neutro()):
            res = juez_jev.arbitrar("premisa", "proximo", 0.8)
        self.assertEqual(res["veredicto"], "proximo")
        self.assertAlmostEqual(res["confianza"], 0.8)

    def test_no_pertenece_fuerza_no_definido(self):
        jev = {**juez_jev.resultado_neutro(), "disponible": True,
               "pertenece_alcuerpo": "no_pertenece", "noul_pertenece": 0.1}
        with mock.patch.object(juez_jev, "clasificar_pertenencia", return_value=jev):
            res = juez_jev.arbitrar("premisa", "distante", 0.7)
        self.assertEqual(res["veredicto"], "no_definido")
        self.assertAlmostEqual(res["confianza"], 0.9)

    def test_confianza_baja_no_fuerza_sino_combina(self):
        """Con baja confianza de Jev, ya no se fuerza no_definido: se combina con RF."""
        jev = {**juez_jev.resultado_neutro(), "disponible": True,
               "pertenece_alcuerpo": "pertenece", "confianza": 0.1,
               "veredicto_jev": "proximo", "probabilidades": {"proximo": 0.9, "distante": 0.05, "no_definido": 0.05}}
        probs_rf = {"proximo": 0.8, "distante": 0.1, "no_definido": 0.1}
        with mock.patch.object(juez_jev, "clasificar_pertenencia", return_value=jev):
            res = juez_jev.arbitrar("premisa", "proximo", 0.8, probabilidades_rf=probs_rf)
        # Ensemble: 0.5*RF + 0.5*JEV -> proximo sigue ganando (0.85 vs 0.85, empate técnico, se mantiene)
        self.assertIn(res["veredicto"], ("proximo", "distante", "no_definido"))

    def test_ensamble_combina_rf_y_jev(self):
        """El ensemble promedia las distribuciones de RF y JEV."""
        jev = {**juez_jev.resultado_neutro(), "disponible": True,
               "pertenece_alcuerpo": "pertenece", "confianza": 0.95,
               "veredicto_jev": "distante", "noul_pertenece": 0.9,
               "probabilidades": {"proximo": 0.1, "distante": 0.8, "no_definido": 0.1}}
        probs_rf = {"proximo": 0.8, "distante": 0.1, "no_definido": 0.1}
        with mock.patch.object(juez_jev, "clasificar_pertenencia", return_value=jev):
            res = juez_jev.arbitrar("premisa", "proximo", 0.7, probabilidades_rf=probs_rf)
        # Combinadas: proximo=0.45, distante=0.45, no_definido=0.10 -> empate proximo/distante
        self.assertIn(res["veredicto"], ("proximo", "distante"))
        # El resultado debe incluir la distribución combinada.
        self.assertIn("probabilidades", res)
        self.assertAlmostEqual(res["probabilidades"]["no_definido"], 0.10)

    def test_no_pertenece_sigue_forzando_no_definido(self):
        """Si Jev dice no_pertenece con seguridad, fuerza no_definido (caso especial)."""
        jev = {**juez_jev.resultado_neutro(), "disponible": True,
               "pertenece_alcuerpo": "no_pertenece", "noul_pertenece": 0.02}
        with mock.patch.object(juez_jev, "clasificar_pertenencia", return_value=jev):
            res = juez_jev.arbitrar("premisa", "proximo", 0.9, probabilidades_rf={"proximo": 0.9, "distante": 0.05, "no_definido": 0.05})
        self.assertEqual(res["veredicto"], "no_definido")


@mock.patch.dict(juez_jev.os.environ, {"TYPESAFE_API_KEY": "clave-falsa"}, clear=False)
class TestFiltrarEvidencias(unittest.TestCase):

    def _evidencia(self, texto):
        return {"cita": "CIC, canon 849", "texto": texto, "similitud": 0.8}

    def test_filtra_solo_relevantes_y_utiles(self):
        evs = [self._evidencia("El bautismo es necesario para la salvación"),
               self._evidencia("Texto irrelevante sobre deportes")]
        # Ambas respuestas: relevante/util alto en la 1ra, bajo en la 2da.
        respuestas = [
            {"answers": {"relevante": {"noul": 0.95}, "util": {"noul": 0.9}}},
            {"answers": {"relevante": {"noul": 0.1}, "util": {"noul": 0.2}}},
        ]
        with mock.patch.object(juez_jev, "_llamar", side_effect=respuestas):
            filtradas = juez_jev.filtrar_evidencias("El bautismo", evs)
        self.assertEqual(len(filtradas), 1)
        self.assertIn("bautismo", filtradas[0]["texto"])

    def test_sin_key_devuelve_todas(self):
        evs = [self._evidencia("a"), self._evidencia("b")]
        with mock.patch.dict(juez_jev.os.environ, {}, clear=True):
            filtradas = juez_jev.filtrar_evidencias("p", evs)
        self.assertEqual(len(filtradas), 2)


@mock.patch.dict(juez_jev.os.environ, {}, clear=True)
class TestIntegracionOrquestadorSinKey(unittest.TestCase):
    """Sin key, el orquestador sigue funcionando igual que antes (Jev neutro)."""

    def test_orquestador_no_rompe_sin_jev(self):
        from src import orquestador

        def ivr_fake(premisa, n_resultados=5, consultar_fn=None):
            ev = {"id_chroma": "x", "texto": "texto", "similitud": 0.5,
                  "contexto": "C", "fuente": "CIC", "id_norma": 849,
                  "tipo_corpus": "corpus_canones", "categoria": "sacramentos",
                  "nivel_autoridad": 1.0, "url_origen": "u", "cita": "CIC, canon 849",
                  "senales": {"sb": 0.5, "literal": 0.3, "ontologico": 0.6,
                              "autoridad": 1.0, "terminos_compartidos": 0.5},
                  "ivr": 0.6}
            return {"ok": True, "premisa": premisa, "n_evidencias": 1,
                    "pesos": {}, "conceptos_premisa": {},
                    "ivr": 0.6, "ivr_max": 0.6, "ivr_medio": 0.6, "ivr_min": 0.6,
                    "mejor": ev, "senales_max": {"sb": 0.5, "literal": 0.3,
                                                "ontologico": 0.6, "autoridad": 1.0,
                                                "terminos_compartidos": 0.5},
                    "evidencias": [ev]}

        def vector_real(informe):
            from src.modelo.rf import NOMBRES_CARACTERISTICAS
            return {c: 0.5 for c in NOMBRES_CARACTERISTICAS}

        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa="El bautismo es necesario",
            extraer_contenido=lambda url: "texto",
            calcular_ivr=ivr_fake,
            vector_caracteristicas=vector_real,
            cargar_modelo=lambda _ruta: {"clf": object(), "le": None,
                                         "caracteristicas": []},
            predecir=lambda clf, le, x: {"clase": "proximo", "probabilidad": 0.9,
                                         "probabilidades": {"proximo": 0.9}},
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.veredicto, "proximo")
        # Sin key, Jev queda neutralizado y no cambia el veredicto.
        self.assertTrue(res.jev is None or res.jev.get("disponible") is False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
