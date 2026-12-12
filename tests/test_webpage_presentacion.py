"""Pruebas de la capa de presentación web (src/webpage/presentacion.py)."""
import unittest

from src.webpage.presentacion import _contexto_corto, segmentar_texto


def _premisa(inicio, fin, ivr):
    return {"palabra_inicio": inicio, "palabra_fin": fin, "ivr": ivr}


class TestSegmentarTexto(unittest.TestCase):
    def test_reconstruye_el_texto_exacto(self):
        texto = "  uno dos\n\ntres  cuatro cinco\n"
        tramos = segmentar_texto(texto, [_premisa(1, 4, 0.6)])
        self.assertEqual("".join(t["texto"] for t in tramos), texto)

    def test_marca_las_palabras_de_cada_premisa(self):
        tramos = segmentar_texto("a b c d e", [_premisa(1, 3, 0.6)])
        self.assertEqual(
            [(t["texto"], t["premisa"]) for t in tramos],
            [("a ", None), ("b c", 0), (" d e", None)],
        )

    def test_solape_se_asigna_a_la_premisa_de_mayor_ivr(self):
        tramos = segmentar_texto("a b c d e", [_premisa(0, 3, 0.6), _premisa(2, 5, 0.7)])
        marcados = [(t["texto"], t["premisa"]) for t in tramos if t["premisa"] is not None]
        self.assertEqual(marcados, [("a b", 0), ("c d e", 1)])

    def test_inicio_solo_en_el_primer_tramo_de_cada_premisa(self):
        # La premisa 0 queda partida en dos tramos por la 1 (de mayor IVR).
        tramos = segmentar_texto("a b c d e", [_premisa(0, 5, 0.6), _premisa(2, 3, 0.9)])
        inicios = [(t["premisa"], t["inicio"]) for t in tramos if t["premisa"] is not None]
        self.assertEqual(inicios, [(0, True), (1, True), (0, False)])

    def test_sin_premisas_un_solo_tramo(self):
        self.assertEqual(segmentar_texto("a b", []), [{"texto": "a b", "premisa": None, "inicio": False}])

    def test_texto_vacio(self):
        self.assertEqual(segmentar_texto("", [_premisa(0, 1, 0.6)]), [])


class TestContextoCorto(unittest.TestCase):
    def test_ultimo_nivel_en_minusculas(self):
        self.assertEqual(
            _contexto_corto("LIBRO II > Art. 2 – DE LOS OBISPOS DIOCESANOS (Cann. 381-402)"),
            "Art. 2 – De los obispos diocesanos (Cann. 381-402)",
        )

    def test_respeta_numeros_romanos(self):
        self.assertEqual(_contexto_corto("TÍTULO VII – DEL MATRIMONIO"), "Título VII – Del matrimonio")

    def test_vacio(self):
        self.assertIsNone(_contexto_corto(None))
