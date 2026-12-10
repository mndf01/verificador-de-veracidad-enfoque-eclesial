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
            vector_caracteristicas=_vector_real,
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
            vector_caracteristicas=_vector_real,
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

    def test_paridad_exacta_entrenamiento_vs_inferencia_en_vivo(self):
        """Entrenamiento (procesar_noticia+agregar_features) e inferencia (orquestador+vector_caracteristicas)
        deben producir exactamente el mismo vector de 12 señales puras (sin fuga de ivr_medio)."""
        from src.dataset.agregacion import agregar_features
        from src.dataset.generador import UrlNoticia, procesar_noticia
        from src.modelo.rf import CARACTERISTICAS_SIN_IVR
        from src.vectorizacion import ivr

        # Simula ventanas con señales distintas (SB, literal, SO, J) para detectar cualquier desfase
        def ivr_determinista(ventana: str, n_resultados: int = 5, consultar_fn=None) -> dict:
            n_pal = len(ventana.split())
            s1 = 0.60 + (n_pal % 7) * 0.03
            s2 = 0.50 + (n_pal % 5) * 0.02
            l1 = 0.04 + (n_pal % 4) * 0.02
            l2 = 0.01 + (n_pal % 3) * 0.01
            so1 = 0.80 if n_pal % 2 == 0 else 0.50
            j1 = 0.85
            ivr1 = round(0.4 * s1 + 0.25 * l1 + 0.2 * so1 + 0.15 * j1, 6)
            ivr2 = round(0.4 * s2 + 0.25 * l2 + 0.2 * 0.0 + 0.15 * 0.55, 6)
            ev1 = {**_EVIDENCIA, "senales": {"sb": s1, "literal": l1, "ontologico": so1, "autoridad": j1, "terminos_compartidos": 0.2}, "ivr": ivr1}
            ev2 = {**_EVIDENCIA, "senales": {"sb": s2, "literal": l2, "ontologico": 0.0, "autoridad": 0.55, "terminos_compartidos": 0.1}, "ivr": ivr2}
            return {
                "ok": True,
                "premisa": ventana,
                "n_evidencias": 2,
                "pesos": {"sb": 0.4, "literal": 0.25, "ontologico": 0.2, "autoridad": 0.15},
                "conceptos_premisa": {"ID_BAUTISMO": "Sacramentos y Liturgia"},
                "ivr": ivr1,
                "ivr_max": ivr1,
                "ivr_medio": (ivr1 + ivr2) / 2,
                "ivr_min": ivr2,
                "mejor": ev1,
                "senales_max": {"sb": s1, "literal": l1, "ontologico": so1, "autoridad": j1, "terminos_compartidos": 0.2},
                "evidencias": [ev1, ev2],
            }

        for nombre_caso, texto in [
            ("una_ventana", "palabra " * 90),
            ("multi_ventana", "palabra " * 420),
        ]:
            with self.subTest(caso=nombre_caso):
                # 1. Ruta de entrenamiento
                item = UrlNoticia(id=1, url="https://ejemplo.com/n", categoria="afin", titulo="T", relevancia="5", dominio="ejemplo.com")
                proc = procesar_noticia(item, extraer_contenido=lambda _u: texto, calcular_ivr=ivr_determinista)
                vec_train = agregar_features(proc)

                # 2. Ruta de inferencia en vivo (orquestador + ivr.vector_caracteristicas)
                capturado = {}
                def _capturar_pred(clf, le, x_row):
                    capturado["x_row"] = x_row
                    return _pred_fake(clf, le, x_row)

                orquestador.evaluar_noticia(
                    url="https://ejemplo.com/n",
                    premisa=texto,
                    extraer_contenido=lambda _u: texto,
                    calcular_ivr=ivr_determinista,
                    vector_caracteristicas=ivr.vector_caracteristicas,
                    cargar_modelo=lambda _r: _modelo_fake(),
                    predecir=_capturar_pred,
                )
                vec_live = dict(zip(CARACTERISTICAS_SIN_IVR, capturado["x_row"]))

                for col in CARACTERISTICAS_SIN_IVR:
                    self.assertAlmostEqual(
                        vec_train[col],
                        vec_live[col],
                        places=10,
                        msg=f"Desfase en feature '{col}' ({nombre_caso}): train={vec_train[col]} vs live={vec_live[col]}",
                    )
                # Confirmar que literal_medio refleja señal literal real (<< ivr_medio), sin fuga
                self.assertLess(vec_train["literal_medio"], 0.15)
                self.assertNotAlmostEqual(vec_train["literal_medio"], vec_train["ivr_medio"], places=2)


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
