"""Tests de `src.orquestador` (la capa lógica que une web_extractor → IVR → RF).

Siguiendo el patrón de `test_web_extractor` y `test_ivr`, se prueban los flujos
SIN red y SIN Chroma real inyectando dobles: funciones fake de `extraer_contenido`,
`extraer_titular`, `calcular_ivr`, `vector_caracteristicas`, `cargar_modelo` y
`predecir`. Así se valida la orquestación (orden, manejo de errores, contrato del
ResultadoEvaluacion) sin depender de servicios externos.

No se ejecuta ningún pipeline real: solo se verifica la lógica de enlace.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path as _P

# Anclar la raíz del proyecto para importar `src.orquestador` en tests aislados.
_RAIZ = _P(__file__).resolve().parents[1]
if _RAIZ not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from src import orquestador  # noqa: E402


# ----------------------------------------------------------------------------------------
# Dobles (fakes) para no tocar red / Chroma / modelo
# ----------------------------------------------------------------------------------------
_EVIDENCIA = {
    "id_chroma": "x",
    "texto": "La Iglesia Católica enseña que el bautismo es necesario para la salvación.",
    "similitud": 0.75,
    "contexto": "CIC > Libro IV",
    "fuente": "CIC",
    "id_norma": 849,
    "tipo_corpus": "corpus_canones",
    "categoria": "sacramentos",
    "nivel_autoridad": 1.0,
    "url_origen": "https://www.vatican.va/",
    "cita": "CIC, canon 849",
}


def _informe_fake(premisa: str) -> dict:
    """Informe IVR sintético con la forma que consume el RF (vector_caracteristicas)."""
    ev = {**_EVIDENCIA, "senales": {"sb": 0.5, "literal": 0.3, "ontologico": 0.6, "autoridad": 1.0,
                                    "terminos_compartidos": 0.5}, "ivr": 0.6}
    return {
        "ok": True,
        "premisa": premisa,
        "n_evidencias": 1,
        "pesos": {"sb": 0.4, "literal": 0.25, "ontologico": 0.2, "autoridad": 0.15},
        "conceptos_premisa": {"bautismo": "sacramentos"},
        "ivr": 0.6, "ivr_max": 0.6, "ivr_medio": 0.6, "ivr_min": 0.6,
        "mejor": ev,
        "senales_max": {"sb": 0.5, "literal": 0.3, "ontologico": 0.6, "autoridad": 1.0,
                        "terminos_compartidos": 0.5},
        "evidencias": [ev],
    }


def _vector_real(informe: dict) -> dict:
    from src.modelo.rf import NOMBRES_CARACTERISTICAS
    return {c: 0.5 for c in NOMBRES_CARACTERISTICAS}


def _modelo_fake():
    return {"clf": object(), "le": None}


def _pred_fake(clf, le, x_row):
    return {"clase": "proximo", "probabilidad": 0.91,
            "probabilidades": {"proximo": 0.91, "distante": 0.05, "no_definido": 0.04}}


class TestEvaluarNoticia(unittest.TestCase):
    """Flujo feliz y manejo de errores con todas las dependencias inyectadas."""

    def test_flujo_completo_con_premisa_manual(self):
        """Con una premisa explícita no se necesita extraer el titular."""
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa="El bautismo es necesario",
            extraer_contenido=lambda url: "texto de la noticia",
            calcular_ivr=_informe_fake,
            vector_caracteristicas=_vector_real,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.veredicto, "proximo")
        self.assertAlmostEqual(res.probabilidad, 0.91)
        self.assertEqual(res.informe_ivr["n_evidencias"], 1)

    def test_deriva_premisa_del_titular(self):
        """Con premisa_modo='titulo', se usa el titular extraído como premisa."""
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa=None,
            premisa_modo="titulo",
            extraer_contenido=lambda url: "texto",
            extraer_titular=lambda url: "El papa se reúne con obispos",
            calcular_ivr=_informe_fake,
            vector_caracteristicas=_vector_real,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.premisa, "El papa se reúne con obispos")
        self.assertEqual(res.titular_sugerido, "El papa se reúne con obispos")

    def test_por_defecto_usa_el_cuerpo_completo(self):
        """Por defecto (premisa_modo='cuerpo') la premisa es el texto completo.

        Es la coherencia con el entrenamiento: el dataset se construye con ventanas
        del cuerpo de la noticia, no con el titular.
        """
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa=None,
            extraer_contenido=lambda url: "cuerpo completo de la noticia",
            extraer_titular=lambda url: "Titular corto",
            calcular_ivr=_informe_fake,
            vector_caracteristicas=_vector_real,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.premisa, "cuerpo completo de la noticia")
        self.assertEqual(res.titular_sugerido, "Titular corto")

    def test_premisa_explicita_no_se_sobreescribe_con_el_cuerpo(self):
        """Si el usuario da una premisa explícita, `premisa_modo='cuerpo'` NO la pisa.

        Regresión: antes, elegir `premisa_modo='cuerpo'` sustituía SIEMPRE la premisa
        por el texto de la noticia. Eso rompía el caso de una afirmación concreta a
        contrastar y hacía inútil `--pdf` (el PDF hablaba de un tema y la noticia de otro).
        """
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa="Afirmación concreta a verificar",
            extraer_contenido=lambda url: "cuerpo completo de la noticia",
            calcular_ivr=_informe_fake,
            vector_caracteristicas=_vector_real,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.premisa, "Afirmación concreta a verificar")

    def test_falla_si_contenido_y_premisa_ausentes(self):
        """Sin texto extraído y sin premisa manual → error, ok=False."""
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com",
            premisa=None,
            extraer_contenido=lambda url: None,
            extraer_titular=lambda url: None,
        )
        self.assertFalse(res.ok)
        self.assertTrue(res.errores)

    def test_falla_sin_titular_desde_url(self):
        """Hay contenido pero no titular y no se pasó premisa → no se puede derivar."""
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com",
            premisa=None,
            extraer_contenido=lambda url: "texto",
            extraer_titular=lambda url: None,
        )
        self.assertFalse(res.ok)
        self.assertIn("titular", (res.errores[0] if res.errores else ""))

    def test_ivr_sin_evidencias_aborta_con_motivo(self):
        """Si el IVR devuelve ok=False, el orquestador informa el motivo."""
        def ivr_vacio(premisa):
            return {"ok": False, "premisa": premisa, "motivo": "sin evidencias recuperadas",
                    "n_evidencias": 0, "ivr": 0.0, "evidencias": []}
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com",
            premisa="premisa",
            extraer_contenido=lambda url: "texto",
            calcular_ivr=ivr_vacio,
        )
        self.assertFalse(res.ok)
        self.assertTrue(any("sin evidencias" in e for e in res.errores))
        self.assertFalse(res.informe_ivr.get("ok"))

    def test_sin_modelo_rf_reporta_error(self):
        """Si falta el modelo RF persistido, se reporta y sugiere entrenar."""
        def cargar_modelo_roto(ruta):
            raise FileNotFoundError("modelo no existe")
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com",
            premisa="premisa",
            extraer_contenido=lambda url: "texto",
            calcular_ivr=_informe_fake,
            vector_caracteristicas=_vector_real,
            cargar_modelo=cargar_modelo_roto,
        )
        self.assertFalse(res.ok)
        self.assertTrue(any("modelo" in e.lower() for e in res.errores))

    def test_errores_en_predecir_se_capturan(self):
        """Si predecir lanza, el orquestador no revienta y deja error."""
        def predecir_roto(clf, le, x):
            raise RuntimeError("fallo de prediccion")
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com",
            premisa="premisa",
            extraer_contenido=lambda url: "texto",
            calcular_ivr=_informe_fake,
            vector_caracteristicas=_vector_real,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=predecir_roto,
        )
        self.assertFalse(res.ok)
        self.assertTrue(any("predecir" in e.lower() for e in res.errores))

    def test_flujo_con_pdf_expansion_dinamica(self):
        """Cuando se pasa ruta_pdf, se carga el PDF y se inyecta consultar_combinado al IVR."""
        cargados = []
        usados = []

        def fake_cargar_pdf(ruta):
            cargados.append(str(ruta))
            return {"nombre": "Decreto 12/2024", "fragmentos": 9}

        def fake_consultar_combinado(premisa, n):
            return [_EVIDENCIA]

        def fake_ivr_con_fn(premisa, n_resultados=5, consultar_fn=None):
            usados.append(consultar_fn)
            return _informe_fake(premisa)

        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa="El bautismo es necesario",
            ruta_pdf="decreto.pdf",
            extraer_contenido=lambda url: "texto",
            calcular_ivr=fake_ivr_con_fn,
            cargar_pdf_dinamico=fake_cargar_pdf,
            consultar_combinado=fake_consultar_combinado,
            vector_caracteristicas=_vector_real,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )
        self.assertTrue(res.ok)
        self.assertEqual(len(cargados), 1)
        self.assertEqual(usados, [fake_consultar_combinado])
        self.assertIn("expansion_dinamica", res.informe_ivr)


class TestPremisaLargaConVentanas(unittest.TestCase):
    """Una premisa larga se trocea en ventanas y se agrega como en el entrenamiento."""

    def test_premisa_larga_se_ventanea_y_agrega(self):
        """Con >175 palabras, el orquestador llama al IVR por ventana y agrega ivr_max."""
        llamadas: list[str] = []

        # Texto de ~400 palabras: debe generar >= 2 ventanas de 175 (solape 50).
        premisa_larga = "palabra " * 400

        def ivr_por_ventana(premisa, n_resultados=5, consultar_fn=None):
            llamadas.append(premisa)
            # IVR proporcional al nº de palabras para distinguir ventanas en el agregado.
            n_pal = len(premisa.split())
            ivr = round(0.3 + 0.05 * (n_pal % 10), 3)
            ev = {**_EVIDENCIA, "senales": {"sb": 0.5, "literal": 0.3, "ontologico": 0.6,
                                                "autoridad": 1.0, "terminos_compartidos": 0.5},
                  "ivr": ivr}
            return {
                "ok": True, "premisa": premisa, "n_evidencias": 1,
                "pesos": {"sb": 0.4, "literal": 0.25, "ontologico": 0.2, "autoridad": 0.15},
                "conceptos_premisa": {"bautismo": "sacramentos"},
                "ivr": ivr, "ivr_max": ivr, "ivr_medio": ivr, "ivr_min": ivr,
                "mejor": ev, "senales_max": {"sb": 0.5, "literal": 0.3,
                                               "ontologico": 0.6, "autoridad": 1.0,
                                               "terminos_compartidos": 0.5},
                "evidencias": [ev],
            }

        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa=premisa_larga,
            extraer_contenido=lambda url: "texto de la noticia",
            calcular_ivr=ivr_por_ventana,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )

        self.assertTrue(res.ok)
        # Se invocó al IVR una vez por ventana (más de 1 llamada = se ventaneó).
        self.assertGreaterEqual(len(llamadas), 2)
        # Todas las llamadas son ventanas de <=175 palabras (no el texto completo).
        self.assertTrue(all(len(v.split()) <= 175 for v in llamadas))
        # El informe agregado tiene los ivr_* como estadísticas de las ventanas.
        informe = res.informe_ivr
        self.assertTrue(informe["ok"])
        self.assertEqual(informe["ivr_max"], max(v["ivr_max"] for v in [
            {"ivr_max": 0.3 + 0.05 * (len(x.split()) % 10)} for x in llamadas]))

    def test_premisa_corta_no_se_ventanea(self):
        """Con <=175 palabras se hace UNA sola llamada al IVR (sin ventanear)."""
        llamadas = []

        def ivr_simple(premisa, n_resultados=5, consultar_fn=None):
            llamadas.append(premisa)
            return _informe_fake(premisa)

        res = orquestador.evaluar_noticia(
            url="https://ejemplo.com/noticia",
            premisa="El bautismo es necesario para la salvacion",
            extraer_contenido=lambda url: "texto",
            calcular_ivr=ivr_simple,
            cargar_modelo=lambda _ruta: _modelo_fake(),
            predecir=_pred_fake,
        )
        self.assertTrue(res.ok)
        self.assertEqual(len(llamadas), 1)


class TestVectorDelModelo(unittest.TestCase):
    """El vector que recibe el RF excluye las columnas `ivr_*` (decisión D19)."""

    def test_x_de_informe_no_incluye_ivr(self):
        from src.modelo.rf import CARACTERISTICAS_SIN_IVR, _X_de_informe

        informe = {
            "ok": True,
            "n_evidencias": 2,
            "conceptos_premisa": {"ID_BAUTISMO": "Sacramentos"},
            "ivr_max": 0.8, "ivr_medio": 0.7, "ivr_min": 0.6,
            "senales_max": {"sb": 0.9, "literal": 0.5, "ontologico": 0.6,
                            "autoridad": 1.0, "terminos_compartidos": 0.4},
            "evidencias": [
                {"senales": {"sb": 0.9, "literal": 0.5, "ontologico": 0.6,
                             "autoridad": 1.0, "terminos_compartidos": 0.4}},
                {"senales": {"sb": 0.7, "literal": 0.3, "ontologico": 0.5,
                             "autoridad": 1.0, "terminos_compartidos": 0.2}},
            ],
        }
        vector = _X_de_informe(informe)
        self.assertEqual(len(vector), len(CARACTERISTICAS_SIN_IVR))
        self.assertEqual(len(vector), 12)
        self.assertNotIn("ivr_max", CARACTERISTICAS_SIN_IVR)
        # Las señales puras sí están.
        for nombre in ("sb_max", "literal_medio", "ontologico_max", "autoridad_max"):
            self.assertIn(nombre, CARACTERISTICAS_SIN_IVR)


def _texto_palabras(n: int, prefijo: str = "w") -> str:
    return " ".join(f"{prefijo}{i}" for i in range(n))


def _ivr_por_contenido(premisa: str, **_kw) -> dict:
    """IVR fake que depende del texto: alto si la ventana contiene 'bautismo'.

    Devuelve 5 evidencias, para comprobar que se recortan a `max_evidencias`.
    """
    alto = "bautismo" in premisa
    valor = 0.62 if alto else 0.40
    evs = [
        {**_EVIDENCIA, "cita": f"CIC, canon {849 + k}", "origen": "corpus",
         "senales": {"sb": 0.7, "literal": 0.2, "ontologico": 0.5 if alto else None,
                     "autoridad": 1.0, "terminos_compartidos": 0.5},
         "ivr": valor - 0.01 * k}
        for k in range(5)
    ]
    return {
        "ok": True,
        "premisa": premisa,
        "n_evidencias": len(evs),
        "conceptos_premisa": {"ID_BAUTISMO": "Sacramentos"} if alto else {},
        "ivr": valor, "ivr_max": valor, "ivr_medio": valor - 0.02, "ivr_min": valor - 0.04,
        "mejor": evs[0],
        "senales_max": {"sb": 0.7, "literal": 0.2, "ontologico": 0.5 if alto else None,
                        "autoridad": 1.0, "terminos_compartidos": 0.5},
        "evidencias": evs,
    }


class TestEvaluarVentanasDestacadas(unittest.TestCase):
    """`evaluar_ventanas_destacadas` devuelve todas las ventanas sobre el umbral."""

    def setUp(self):
        # 450 palabras → ventanas que empiezan en 0, 125, 250, 375 (4 ventanas).
        palabras = _texto_palabras(450).split()
        palabras[10] = "bautismo"     # solo en la ventana 0
        palabras[300] = "bautismo"    # solo en la ventana 2 (palabras 250–424)
        self.texto = " ".join(palabras)

    def test_globales_identicos_a_evaluar_con_ventanas(self):
        inf_a, car_a = orquestador._evaluar_con_ventanas(self.texto, _ivr_por_contenido, 5)
        inf_b, car_b, _ = orquestador.evaluar_ventanas_destacadas(self.texto, _ivr_por_contenido, 5)
        self.assertEqual(car_a, car_b)
        self.assertEqual(inf_a, inf_b)

    def test_devuelve_solo_ventanas_sobre_umbral_en_orden(self):
        _, _, destacadas = orquestador.evaluar_ventanas_destacadas(
            self.texto, _ivr_por_contenido, 5, umbral=0.55)
        self.assertEqual([p["indice"] for p in destacadas], [0, 2])
        for p in destacadas:
            self.assertIn("bautismo", p["texto"])
            self.assertGreaterEqual(p["ivr"], 0.55)
            self.assertEqual(p["conceptos"], {"ID_BAUTISMO": "Sacramentos"})
        self.assertEqual((destacadas[1]["palabra_inicio"], destacadas[1]["palabra_fin"]), (250, 425))
        # La posición coincide con el texto devuelto.
        p = destacadas[1]
        self.assertEqual(" ".join(self.texto.split()[p["palabra_inicio"]:p["palabra_fin"]]), p["texto"])

    def test_umbral_configurable(self):
        _, _, todas = orquestador.evaluar_ventanas_destacadas(
            self.texto, _ivr_por_contenido, 5, umbral=0.3)
        self.assertEqual(len(todas), 4)
        _, _, ninguna = orquestador.evaluar_ventanas_destacadas(
            self.texto, _ivr_por_contenido, 5, umbral=0.9)
        self.assertEqual(ninguna, [])

    def test_recorta_evidencias_y_expone_texto_de_la_norma(self):
        _, _, destacadas = orquestador.evaluar_ventanas_destacadas(
            self.texto, _ivr_por_contenido, 5, max_evidencias=3)
        evs = destacadas[0]["evidencias"]
        self.assertEqual(len(evs), 3)
        self.assertEqual(evs[0]["cita"], "CIC, canon 849")
        self.assertIn("bautismo", evs[0]["texto"])
        self.assertEqual(evs[0]["origen"], "corpus")
        self.assertIn("universal", evs[0]["nivel_label"].lower())
        self.assertEqual(set(evs[0]["senales"]), {"sb", "literal", "ontologico", "autoridad"})

    def test_sin_modelo_no_hay_veredicto_por_premisa(self):
        _, _, destacadas = orquestador.evaluar_ventanas_destacadas(self.texto, _ivr_por_contenido, 5)
        self.assertIsNone(destacadas[0]["veredicto"])
        self.assertIsNone(destacadas[0]["error_veredicto"])

    def test_con_modelo_predice_cada_premisa_con_sus_propias_features(self):
        from src.modelo.rf import CARACTERISTICAS_SIN_IVR

        vistos = []

        def pred(clf, le, x_row):
            vistos.append(x_row)
            return _pred_fake(clf, le, x_row)

        _, _, destacadas = orquestador.evaluar_ventanas_destacadas(
            self.texto, _ivr_por_contenido, 5, modelo=_modelo_fake(), predecir=pred)
        self.assertEqual(len(vistos), 2)
        self.assertTrue(all(len(x) == len(CARACTERISTICAS_SIN_IVR) for x in vistos))
        self.assertEqual(destacadas[0]["veredicto"], "proximo")
        self.assertIn("próximo", destacadas[0]["veredicto_etiqueta"])
        self.assertAlmostEqual(destacadas[0]["probabilidad"], 0.91)

    def test_error_al_predecir_una_premisa_no_rompe_el_resto(self):
        def pred_roto(clf, le, x):
            raise ValueError("boom")

        inf, car, destacadas = orquestador.evaluar_ventanas_destacadas(
            self.texto, _ivr_por_contenido, 5, modelo=_modelo_fake(), predecir=pred_roto)
        self.assertTrue(car)
        self.assertEqual(len(destacadas), 2)
        self.assertIn("boom", destacadas[0]["error_veredicto"])
        self.assertIsNone(destacadas[0]["veredicto"])

    def test_ventanas_fallidas_se_ignoran(self):
        def ivr_falla_en_bautismo(premisa, **_kw):
            if "bautismo" in premisa:
                return {"ok": False, "motivo": "x", "evidencias": []}
            return _ivr_por_contenido(premisa)

        _, car, destacadas = orquestador.evaluar_ventanas_destacadas(
            self.texto, ivr_falla_en_bautismo, 5, umbral=0.3)
        self.assertTrue(car)
        self.assertEqual([p["indice"] for p in destacadas], [1, 3])

    def _evaluar_noticia(self, **kw):
        return orquestador.evaluar_noticia(
            url="https://ejemplo.test/n", premisa=self.texto,
            extraer_contenido=lambda _u: self.texto,
            calcular_ivr=_ivr_por_contenido,
            cargar_modelo=lambda _r: _modelo_fake(),
            predecir=_pred_fake, **kw)

    def test_evaluar_noticia_rellena_premisas_destacadas_si_se_pide(self):
        res = self._evaluar_noticia(con_premisas_destacadas=True)
        self.assertTrue(res.ok)
        self.assertEqual([p["indice"] for p in res.premisas_destacadas], [0, 2])
        self.assertEqual(res.premisas_destacadas[0]["veredicto"], "proximo")

    def test_evaluar_noticia_sin_opcion_no_calcula_destacadas(self):
        res = self._evaluar_noticia()
        self.assertTrue(res.ok)
        self.assertEqual(res.premisas_destacadas, [])

    def test_evaluar_noticia_veredicto_global_igual_con_y_sin_destacadas(self):
        a = self._evaluar_noticia()
        b = self._evaluar_noticia(con_premisas_destacadas=True)
        self.assertEqual((a.veredicto, a.probabilidad), (b.veredicto, b.probabilidad))
        self.assertEqual(a.informe_ivr, b.informe_ivr)

    def test_evaluar_noticia_carga_el_modelo_una_sola_vez(self):
        cargas = []
        res = orquestador.evaluar_noticia(
            url="https://ejemplo.test/n", premisa=self.texto,
            extraer_contenido=lambda _u: self.texto,
            calcular_ivr=_ivr_por_contenido,
            cargar_modelo=lambda r: cargas.append(r) or _modelo_fake(),
            predecir=_pred_fake, con_premisas_destacadas=True)
        self.assertTrue(res.ok)
        self.assertEqual(len(cargas), 1)

    def test_texto_vacio(self):
        self.assertEqual(
            orquestador.evaluar_ventanas_destacadas("  ", _ivr_por_contenido, 5), (None, {}, []))


class TestVeredictoParaInterfaz(unittest.TestCase):
    def test_mapeo_español(self):
        for clase, esperado in [("proximo", "próximo"), ("distante", "distante"),
                                ("no_definido", "no definido")]:
            res = orquestador.ResultadoEvaluacion(premisa="x", ok=True, veredicto=clase,
                                                  probabilidad=0.9)
            linea = orquestador.veredicto_para_interfaz(res)
            self.assertIn(esperado, linea.lower())

    def test_sin_veredicto_devuelve_sin_veredicto(self):
        res = orquestador.ResultadoEvaluacion(premisa="x", ok=True, veredicto=None)
        self.assertEqual(orquestador.veredicto_para_interfaz(res), "Sin veredicto.")


class TestNivelLabel(unittest.TestCase):
    def test_etiquetas(self):
        self.assertIn("universal", orquestador._nivel_label(1.0).lower())
        self.assertIn("constitución", orquestador._nivel_label(0.85).lower())
        self.assertIn("decreto", orquestador._nivel_label(0.70).lower())
        self.assertIn("compendio", orquestador._nivel_label(0.55).lower())
        self.assertIn("local", orquestador._nivel_label(0.33).lower())
        self.assertIn("Nivel 0.5", orquestador._nivel_label(0.5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
