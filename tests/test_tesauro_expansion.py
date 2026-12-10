"""Pruebas de regresión para la expansión ontológica del tesauro (DDF, Denzinger y Suma Teológica).

Verifica:
  1. Integridad estructural, 0 errores en tesauro_tools.validar() y cobertura de las 7 categorías
     del clasificador (incluida 'Teología Dogmática y Moral').
  2. Invariante de 0 colisiones de stem morfológico (Snowball Spanish) entre conceptos distintos.
  3. Detección positiva de conceptos dogmáticos, morales y del DDF + cálculo real de señal SO
     sobre normas clasificadas como 'Teología Dogmática y Moral'.
  4. Escudo anti-polisemia (Fase 2): 0 falsos positivos sobre noticias seculares de tecnología/IA,
     deportes, gastronomía, viajes ('una cara/caro'), finanzas y política general.
"""
from __future__ import annotations

import json
import unittest

from src.procesamiento_nlp.tesauro_tools import (
    RUTA_TESAURO,
    categorias_del_clasificador,
    validar,
)
from src.vectorizacion import ivr


def cargar_conceptos() -> dict:
    return json.loads(RUTA_TESAURO.read_text(encoding="utf-8-sig"))["conceptos"]


class TestIntegridadExpansionTesauro(unittest.TestCase):
    def setUp(self):
        ivr._indice_tesauro.cache_clear()

    def test_validar_sin_errores_y_todas_las_categorias_del_clasificador_cubiertas(self):
        raw = json.loads(RUTA_TESAURO.read_text(encoding="utf-8-sig"))
        categorias_clf = categorias_del_clasificador()
        self.assertIsNotNone(categorias_clf)
        hallazgos = validar(raw, [], categorias_clf)
        errores = [h for h in hallazgos if h.nivel == "ERROR"]
        avisos_cat = [h for h in hallazgos if h.nivel == "AVISO" and "categoría" in h.mensaje]
        self.assertEqual(errores, [], f"Errores en tesauro.json: {errores}")
        self.assertEqual(avisos_cat, [], f"Categorías inválidas en tesauro.json: {avisos_cat}")

        categorias_tesauro = {c["categoria"] for c in raw["conceptos"].values()}
        self.assertEqual(categorias_tesauro, categorias_clf)
        self.assertIn("Teología Dogmática y Moral", categorias_tesauro)

        n_tdm = sum(1 for c in raw["conceptos"].values() if c["categoria"] == "Teología Dogmática y Moral")
        self.assertGreaterEqual(n_tdm, 25)
        self.assertGreaterEqual(len(raw["conceptos"]), 145)

    def test_cero_colisiones_de_stem_en_todo_el_tesauro(self):
        stems: dict[str, tuple[str, str]] = {}
        for cid, info in cargar_conceptos().items():
            for forma in [info["termino_canonico"]] + list(info["variaciones_lexicas"]):
                stem = ivr._stem_frase(forma)
                self.assertTrue(stem, f"Stem vacío para {cid}: {forma!r}")
                if stem in stems and stems[stem][0] != cid:
                    self.fail(
                        f"Colisión de stem {stem!r}: {cid} ({forma!r}) vs "
                        f"{stems[stem][0]} ({stems[stem][1]!r})"
                    )
                stems[stem] = (cid, forma)


class TestDeteccionNuevosConceptosYSO(unittest.TestCase):
    def setUp(self):
        ivr._indice_tesauro.cache_clear()

    def test_detecta_conceptos_teologia_dogmatica_y_moral(self):
        casos = [
            ("El dogma de la Santísima Trinidad confiesa tres personas divinas.", "ID_SANTISIMA_TRINIDAD"),
            ("La Encarnación del Verbo y la resurrección de Cristo son centrales.", "ID_CRISTOLOGIA_ENCARNACION"),
            ("La nota Mater Populi fidelis analiza los títulos marianos y la Inmaculada Concepción.", "ID_MARIOLOGIA"),
            ("El bautismo borra el pecado original transmitido desde la caída original.", "ID_PECADO_ORIGINAL"),
            ("La doctrina católica distingue entre pecado mortal y pecado venial.", "ID_PECADO_MORAL"),
            ("El Concilio de Trento definió la doctrina de la justificación y la gracia santificante.", "ID_GRACIA_JUSTIFICACION"),
            ("Santo Tomás explica la ley natural y la ley eterna en la Suma Teológica.", "ID_LEY_MORAL_NATURAL"),
            ("Los fieles ofrecen sufragios por los difuntos y las almas del purgatorio.", "ID_PURGATORIO"),
            ("La nota Antiqua et nova reflexiona sobre la ética de la inteligencia artificial.", "ID_INTELIGENCIA_ARTIFICIAL"),
            ("Nuevas normas del Vaticano para el discernimiento de presuntos fenómenos sobrenaturales y apariciones marianas.", "ID_FENOMENOS_SOBRENATURALES"),
            ("El rito del exorcismo ante casos de posesión diabólica.", "ID_DEMONOLOGIA_EXORCISMO"),
            ("Los Padres de la Iglesia y Santo Tomás de Aquino fundamentan la tradición patrística.", "ID_PATRISTICA_ESCOLASTICA"),
        ]
        for texto, cid_esperado in casos:
            with self.subTest(cid=cid_esperado):
                det = ivr.detectar_conceptos(texto)
                self.assertIn(cid_esperado, det)
                self.assertEqual(det[cid_esperado], "Teología Dogmática y Moral")

    def test_detecta_nuevos_conceptos_en_otras_categorias_y_enriquecimientos(self):
        casos = [
            ("El Vademécum procesal detalla la notitia de delicto en los graviora delicta.", "ID_DELITOS_RESERVADOS", "Derecho Penal Eclesiástico"),
            ("El Dicasterio reiteró la incompatibilidad con las asociaciones masónicas y la masonería.", "ID_MASONERIA", "Derecho Penal Eclesiástico"),
            ("La nota doctrinal Una caro expone el elogio de la monogamia frente a la poligamia.", "ID_MONOGAMIA", "Sacramentos y Liturgia"),
            ("La nota Gestis verbisque recuerda la materia y forma para la validez de los sacramentos.", "ID_VALIDEZ_SACRAMENTAL", "Sacramentos y Liturgia"),
            ("Instrucción Libertatis nuntius sobre algunos aspectos de la teología de la liberación.", "ID_TEOLOGIA_LIBERACION", "Doctrina Social y Política"),
            ("El documento aborda la teoría de género y la diferencia sexual.", "ID_ETICA_SEXUAL_GENERO", "Doctrina Social y Política"),
            ("Oeconomicae et pecuniariae quaestiones trata la ética financiera y la justicia conmutativa.", "ID_ETICA_ECONOMICA", "Doctrina Social y Política"),
            ("La Iglesia universal subsiste en la Iglesia católica según el Código de Derecho Canónico.", "ID_ECLESIOLOGIA", "Jerarquía y Gobierno Eclesiástico"),
            # Enriquecimientos de conceptos existentes
            ("El Concilio de Trento definió la transustanciación en el sacrificio de la Misa.", "ID_EUCARISTIA", "Sacramentos y Liturgia"),
            ("La declaración Dignitas infinita reafirma la dignidad ontológica de cada ser humano.", "ID_DIGNIDAD_HUMANA", "Doctrina Social y Política"),
            ("La carta Samaritanus bonus rechaza la obstinación terapéutica en fases críticas y terminales.", "ID_EUTANASIA", "Doctrina Social y Política"),
        ]
        for texto, cid_esperado, cat_esperada in casos:
            with self.subTest(cid=cid_esperado):
                det = ivr.detectar_conceptos(texto)
                self.assertIn(cid_esperado, det)
                self.assertEqual(det[cid_esperado], cat_esperada)

    def test_so_simetrica_funciona_nativamente_en_teologia_dogmatica_y_moral(self):
        premisa = "El Concilio define la doctrina de la gracia santificante y el pecado original."
        norma = "Por la gracia santificante Dios justifica al hombre herido por el pecado original."
        c_p = ivr.detectar_conceptos(premisa)
        c_n = ivr.detectar_conceptos(norma)
        so = ivr.coincidencia_ontologica(c_p, "Teología Dogmática y Moral", conceptos_norma=c_n)
        self.assertIsNotNone(so)
        self.assertGreaterEqual(so, 0.85)

        # Y si la norma es de otra categoría sin conceptos compartidos, SO debe ser 0.0
        so_ajena = ivr.coincidencia_ontologica(
            {"ID_SANTISIMA_TRINIDAD": "Teología Dogmática y Moral"},
            "Derecho Penal Eclesiástico",
            conceptos_norma={"ID_EXCOMUNION": "Derecho Penal Eclesiástico"},
        )
        self.assertEqual(so_ajena, 0.0)


class TestAntiPolisemiaFase2(unittest.TestCase):
    """Escudo de regresión para asegurar que la poda empírica de Fase 2 no se revierta."""

    def setUp(self):
        ivr._indice_tesauro.cache_clear()

    def test_cero_falsos_positivos_en_noticias_seculares_trampa(self):
        noticias_seculares = [
            "OpenAI y Google presentaron nuevos modelos de inteligencia artificial generativa para robótica industrial.",
            "Compramos una cartera y una cara crema hidratante en un hotel caro durante las vacaciones en París.",
            "El delantero argentino despertó una idolatría absoluta en el estadio tras ganar la copa con gracia y virtud deportiva.",
            "Para los chefs italianos poner piña en la pizza es una blasfemia culinaria imperdonable.",
            "El banco central mantuvo los tipos de interés tras analizar el crecimiento del PIB y el mercado inmobiliario.",
            "El parlamento aprobó la reforma fiscal y el presupuesto nacional para energía solar y transporte ferroviario.",
            "El telescopio James Webb detectó nuevas estrellas y exoplanetas en una galaxia lejana.",
            "El nuevo videojuego de rol ofrece un mundo abierto con hechizos y batallas contra dragones.",
            "El coche eléctrico incorporó sistemas de inteligencia artificial para asistencia en autopista.",
            "El tribunal supremo dictó sentencia sobre un litigio mercantil entre dos empresas de telecomunicaciones.",
        ]
        for noticia in noticias_seculares:
            with self.subTest(noticia=noticia[:60]):
                detectados = ivr.detectar_conceptos(noticia)
                self.assertEqual(
                    detectados,
                    {},
                    f"Falso positivo secular detectado {detectados} en: {noticia!r}",
                )


if __name__ == "__main__":
    unittest.main()
