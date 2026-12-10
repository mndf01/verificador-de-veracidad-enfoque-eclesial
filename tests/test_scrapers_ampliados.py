"""Pruebas unitarias (sin red) para los 3 nuevos scrapers y su integración ETL/ChromaDB.

Cubre:
  - Dicasterio para la Doctrina de la Fe (scraper_ddf_v1)
  - Denzinger en Biblia Clerus (scraper_denzinger_v1)
  - Suma Teológica de Santo Tomás de Aquino (scraper_suma_teologica_v1)
  - Reglas del clasificador (clasificador_metadatos_v1) y citas/normalización (chromaDB)
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src.base_datos import chromaDB
from src.corp_extractor.clasificador_corpus import clasificador_metadatos_v1 as clf
from src.corp_extractor.extractores import (
    scraper_ddf_v1 as ddf,
    scraper_denzinger_v1 as dz,
    scraper_suma_teologica_v1 as sumat,
)
from src.procesamiento_nlp.tesauro_tools import categorias_del_clasificador


def _clasificar_temp(fuente: str, datos: list[dict]) -> list[dict]:
    with tempfile.TemporaryDirectory() as d:
        f_in = Path(d) / "in.json"
        f_out = Path(d) / "out.json"
        f_in.write_text(json.dumps({"fuente": fuente, "datos": datos}), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            clf.clasificar_archivo(str(f_in), str(f_out))
        return json.loads(f_out.read_text(encoding="utf-8"))["datos"]


# =====================================================================
# 1. SCRAPER DDF (vatican.va)
# =====================================================================
class TestScraperDDF(unittest.TestCase):
    def test_decodificar_html_maneja_utf8_y_cp1252(self):
        utf8_bytes = "Declaración «Gravis vulneris» — Ñandú".encode("utf-8")
        cp1252_bytes = "Declaración «Dominus Iesus» — español".encode("cp1252")
        self.assertIn("«Gravis vulneris»", ddf.decodificar_html(utf8_bytes))
        self.assertIn("«Dominus Iesus»", ddf.decodificar_html(cp1252_bytes))

    def test_parsear_indice_filtra_espanol_real_y_descarta_mal_etiquetados(self):
        html_indice = """
        <html><body><ul>
          <li>
            <b><a href="https://www.vatican.va/content/romancuria/es/dicasteri/dicastero-dottrina-fede/documenti/ddf_20261125_gravis-vulneris.html">
              Declaración «Gravis vulneris» (1 de diciembre de 2026)</a></b>
            [<a href="https://www.vatican.va/content/romancuria/it/dicasteri/dicastero-dottrina-fede/documenti/ddf_20261125_gravis-vulneris.html">Italiano</a> -
             <a href="https://www.vatican.va/content/romancuria/es/dicasteri/dicastero-dottrina-fede/documenti/ddf_20261125_gravis-vulneris.html">Español</a>]
          </li>
          <li>
            <b><a href="documents/rc_ddf_doc_20260916_nota_it.html">Nota mal enlazada</a></b>
            [<a href="documents/rc_ddf_doc_20260916_nota_it.html">Español</a>]
          </li>
          <li>
            <b><a href="https://www.youtube.com/watch?v=12345">Video de presentación</a></b>
          </li>
          <li>
            <b><a href="documents/rc_con_cfaith_doc_20000806_dominus-iesus_sp.html">Declaración Dominus Iesus</a></b>
            [<a href="documents/rc_con_cfaith_doc_20000806_dominus-iesus_sp.html">Español</a>]
            <ul>
              <li><a href="documents/anexo_sp.html">Nota anexa</a></li>
            </ul>
          </li>
        </ul></body></html>
        """
        docs = ddf.parsear_indice_ddf(html_indice)
        urls = [d["url"] for d in docs]
        self.assertEqual(len(docs), 3)
        self.assertTrue(any("gravis-vulneris.html" in u for u in urls))
        self.assertTrue(any("dominus-iesus_sp.html" in u for u in urls))
        self.assertTrue(any("anexo_sp.html" in u for u in urls))
        self.assertFalse(any("_it.html" in u for u in urls))
        self.assertFalse(any("youtube.com" in u for u in urls))
        # El título del padre no debe arrastrar el texto del <ul> hijo ni los corchetes de idioma
        dom = next(d for d in docs if "dominus-iesus" in d["url"])
        self.assertEqual(dom["titulo"], "Declaración Dominus Iesus")
        self.assertEqual(dom["tipo_documento"], "Declaración")

    def test_parsear_html_ddf_numerado_une_saltos_fuente_y_corta_notas(self):
        html = """
        <html><body>
          <div class="share">Compartir</div>
          <div class="documento">
            <p>[ DE - EN - ES - FR - IT ]</p>
            <p>DICASTERIO PARA LA DOCTRINA DE LA FE</p>
            <p><b>INTRODUCCIÓN</b></p>
            <p>1. El Señor Jesús confió a sus discípulos
               el mandato de anunciar el Evangelio a todas las naciones<a name="_ftnref1" href="#_ftn1">[1]</a>.</p>
            <p>2. La Iglesia custodia fielmente este depósito revelado en la Tradición apostólica.</p>
            <p>3. Por tanto, toda enseñanza contraria se aparta de la fe católica.</p>
            <p>Joseph Card. Ratzinger</p>
            <p>Prefecto</p>
            <p>________________________________________</p>
            <p><a name="_ftn1" href="#_ftnref1">[1]</a> Cf. Concilio Vaticano II, Lumen gentium, n. 8.</p>
          </div>
          <footer>Copyright © Dicasterio para la Comunicación</footer>
        </body></html>
        """
        frags = ddf.parsear_html_ddf(
            html,
            url="https://www.vatican.va/ejemplo_sp.html",
            titulo_documento="Declaración de prueba",
            tipo_documento="Declaración",
        )
        self.assertEqual([f["numeral_id"] for f in frags], [1, 2, 3])
        self.assertIn("mandato de anunciar el Evangelio", frags[0]["texto"])
        self.assertNotIn("Lumen gentium", " ".join(f["texto"] for f in frags))
        self.assertNotIn("Prefecto", " ".join(f["texto"] for f in frags))
        self.assertNotIn("Copyright", " ".join(f["texto"] for f in frags))
        self.assertIn("INTRODUCCIÓN", frags[0]["contexto_jerarquico"])

    def test_parsear_html_ddf_sin_numerar_segmenta_por_parrafos(self):
        p1 = "El sacramento del matrimonio ha sido instituido por Cristo para la santificación de los esposos."
        p2 = "La disciplina eclesiástica regula con solicitud pastoral la celebración de los matrimonios mixtos."
        html = f"""
        <html><body>
          <p>SAGRADA CONGREGACIÓN PARA LA DOCTRINA DE LA FE</p>
          <p>{p1}</p>
          <p>{p2}</p>
          <hr>
          <p>[1] Pío XI, Enc. Casti connubii.</p>
        </body></html>
        """
        frags = ddf.parsear_html_ddf(
            html,
            url="https://www.vatican.va/matrimonii_sp.html",
            titulo_documento="Instrucción sobre los matrimonios mixtos",
        )
        self.assertGreaterEqual(len(frags), 1)
        self.assertEqual(frags[0]["numeral_id"], 1)
        self.assertIn("sacramento del matrimonio", frags[0]["texto"])
        self.assertNotIn("Casti connubii", " ".join(f["texto"] for f in frags))

    def test_casos_borde_reales_ddf_corpo_indice_notas_y_zh_cn(self):
        # 1. URL rotulada 'Español' sin sufijo `_sp` debe aceptarse; `_it` sigue rechazándose
        self.assertTrue(ddf.es_url_espanol_ddf("https://www.vatican.va/roman_curia/congregations/cfaith/documents/Lettera-Francesco-al-Prefetto.html", etiquetado_espanol=True))
        self.assertFalse(ddf.es_url_espanol_ddf("https://www.vatican.va/roman_curia/congregations/cfaith/documents/nota_it.html", etiquetado_espanol=True))

        # 2. `<div id="corpo">` con ancla `_ftn1` suelta NO debe descomponerse entero
        #    y `<hr>` antes de `ÍNDICE` ni un título `NOTAS` al inicio deben cortar el texto.
        html = """
        <html><body>
          <div id="corpo" class="rounded">
            <p>[DE - EN - ES - ZH_CN - ZH_TW] CONGREGACIÓN PARA LA DOCTRINA DE LA FE</p>
            <p><b>NOTAS<br/>SOBRE ALGUNOS ASPECTOS DEL FAVOR DE LA FE</b></p>
            <hr/>
            <p>ÍNDICE</p>
            <p>Las personas competentes para instruir casos de favor de la fe son el Obispo diocesano y sus delegados.</p>
            <p>La instrucción del proceso requiere verificación documental rigurosa y testimonio fidedigno.</p>
            <a name="_ftn1" href="#_ftnref1">[1]</a> Nota final suelta dentro de corpo.
          </div>
        </body></html>
        """
        frags = ddf.parsear_html_ddf(
            html,
            url="https://www.vatican.va/favorfidei_sp.html",
            titulo_documento="Notas sobre el favor de la fe",
        )
        texto_total = " ".join(f["texto"] for f in frags)
        self.assertGreaterEqual(len(frags), 1)
        self.assertIn("Obispo diocesano", texto_total)
        self.assertNotIn("ZH_CN", texto_total)

        # 3. Reparación de doble codificación legacy (`&Acirc;\x85` y `LÂÂÂ’Osservatore`)
        self.assertEqual(
            ddf.limpiar_espacios_puntuacion("en el Antiguo TestamentoÂ\x85 y LÂÂÂ’Osservatore"),
            "en el Antiguo Testamento… y L’Osservatore",
        )

        # 4. Subdivisión controlada de bloques largos (>2400 chars) sin perder palabras
        parrafos_largos = [f"Párrafo doctrinal {i} " + ("contenido teológico " * 40) + "." for i in range(1, 6)]
        html_largo = "<html><body>" + "".join(f"<p>{p}</p>" for p in parrafos_largos) + "</body></html>"
        frags_largos = ddf.parsear_html_ddf(
            html_largo,
            url="https://www.vatican.va/largo_sp.html",
            titulo_documento="Carta extensa de prueba",
        )
        self.assertGreater(len(frags_largos), 1)
        self.assertTrue(all(len(f["texto"]) <= 2400 for f in frags_largos))
        self.assertIn("Párrafo doctrinal 1", frags_largos[0]["texto"])
        self.assertIn("Párrafo doctrinal 5", frags_largos[-1]["texto"])

    def test_casos_profundos_ddf_sala_stampa_es_ftn1a_normas_corchete_e_indice_final(self):
        # 1. Boletín multilingüe Sala Stampa (`#es`): debe aislar solo el español
        html_multi = """
        <html><body>
          <p><a name="it"></a>Testo italiano che non deve entrare nel corpus spagnolo.</p>
          <p><a name="es"></a><b>Traduzione in lingua spagnola</b></p>
          <p>Respuesta a una duda sobre la legitimidad de la histerectomía en ciertos casos graves.</p>
          <p>[00014-ES.01]</p>
          <p><a name="en"></a>English text that must also be excluded.</p>
        </body></html>
        """
        frags_es = ddf.parsear_html_ddf(
            html_multi,
            url="https://press.vatican.va/content/salastampa/it/bollettino/00014.html#es",
            titulo_documento="Respuesta histerectomía",
        )
        txt_es = " ".join(f["texto"] for f in frags_es)
        self.assertIn("histerectomía", txt_es)
        self.assertNotIn("Testo italiano", txt_es)
        self.assertNotIn("English text", txt_es)

        # 2. Presentación con `_ftn1a` en el medio + Nota principal + Índice final + Copyright inline
        html_gestis = """
        <html><body>
          <p>Presentación de la Nota sobre la validez de los sacramentos.</p>
          <hr/>
          <p><a name="_ftn1a" href="#_ftnref1a">[1]</a> Cf. Nota doctrinal anterior, n. 2.</p>
          <p>1. La Iglesia custodia fielmente la materia y la forma de los siete sacramentos.</p>
          <p>2. Modificar arbitrariamente la fórmula sacramental invalida el rito celebrado.</p>
          <p>3. Los ministros actúan en nombre de Cristo y de la Iglesia. Copyright © Dicasterio para la Comunicación</p>
          <p><a href="#sec1">Sección 1</a><br/><a href="#sec2">Sección 2</a></p>
        </body></html>
        """
        frags_g = ddf.parsear_html_ddf(
            html_gestis,
            url="https://www.vatican.va/gestis_sp.html",
            titulo_documento="Nota Gestis verbisque",
        )
        txt_g = " ".join(f["texto"] for f in frags_g)
        self.assertIn("siete sacramentos", txt_g)
        self.assertIn("invalida el rito", txt_g)
        self.assertNotIn("Copyright", txt_g)
        self.assertNotIn("Sección 2", txt_g)

        # 3. Artículos normativos numerados con corchetes `[1]`, `[2]` (Cum Sanctissima)
        html_cum = """
        <html><body>
          <p>DECRETO sobre el culto de los Santos en la forma extraordinaria.</p>
          <p>La Congregación ha aprobado las siguientes normas para toda la Iglesia.</p>
          <p>Se establece lo siguiente para los calendarios particulares:</p>
          <p>[1] Por una causa justa puede celebrarse una misa festiva en fiestas de tercera clase.</p>
          <p>[2] Se permite celebrar la misa de cualquier santo inscrito tras 1960.</p>
          <hr/>
          <p>[1] Benedicto XIV, De Servorum Dei Beatificatione, AAS 99 (2007), 798.</p>
        </body></html>
        """
        frags_c = ddf.parsear_html_ddf(
            html_cum,
            url="https://www.vatican.va/cum_sp.html",
            titulo_documento="Decreto Cum Sanctissima",
        )
        txt_c = " ".join(f["texto"] for f in frags_c)
        self.assertIn("misa festiva", txt_c)
        self.assertIn("cualquier santo inscrito", txt_c)
        self.assertNotIn("Beatificatione", txt_c)

        # 4. Limpieza cosmética: 'La Santa Sede', firma sola y notas tras firma en cierre largo
        html_clean = """
        <html><body>
          <p>1. Primer párrafo doctrinal amplio sobre la colaboración entre el hombre y la mujer en la Iglesia.</p>
          <p>2. Segundo párrafo doctrinal que fundamenta la antropología bíblica desde el Génesis.</p>
          <p>3. Tercer párrafo sobre la igual dignidad personal de varón y mujer.</p>
          <p>4. Cuarto párrafo sobre la reciprocidad y complementariedad en la comunión.</p>
          <p>5. Quinto párrafo sobre el testimonio mariano en la vida eclesial.</p>
          <p>6. Sexto párrafo que cierra la Carta con la aprobación pontificia.</p>
          <p>+ Joseph Card. Ratzinger</p>
          <p>Prefecto</p>
          <p>Cf Juan Pablo II, Carta Apost. Mulieris dignitatem (15 de agosto de 1988), 6: AAS 80 (1988), 1662.</p>
          <p>La Santa Sede</p>
          <p>La Santa Sede</p>
        </body></html>
        """
        frags_cl = ddf.parsear_html_ddf(
            html_clean,
            url="https://www.vatican.va/collab_sp.html",
            titulo_documento="Carta colaboración",
        )
        txt_cl = " ".join(f["texto"] for f in frags_cl)
        self.assertIn("aprobación pontificia", txt_cl)
        self.assertNotIn("Mulieris dignitatem", txt_cl)
        self.assertNotIn("La Santa Sede", txt_cl)
        self.assertNotIn("Ratzinger", txt_cl)


# =====================================================================
# 2. SCRAPER DENZINGER (clerus.org)
# =====================================================================
class TestScraperDenzinger(unittest.TestCase):
    def test_parsear_sumario_filtra_paginas_espanol_y_excluye_latin(self):
        html_p0 = """
        <html><body>
          <a href="fe3.htm#a11">1</a>
          <a href="fe3.htm#a13">3</a>
          <a href="fe4.htm#a3a">76</a>
          <a href="ff5.htm#czu">3021</a>
          <a href="pz.htm">Latín</a>
          <a href="index.htm">Inicio</a>
        </body></html>
        """
        paginas = dz.parsear_sumario_denzinger(html_p0)
        self.assertEqual(
            paginas,
            [
                "https://www.clerus.org/bibliaclerusonline/es/fe3.htm",
                "https://www.clerus.org/bibliaclerusonline/es/fe4.htm",
                "https://www.clerus.org/bibliaclerusonline/es/ff5.htm",
            ],
        )

    def test_parsear_pagina_extrae_ds_dz_limpia_ictus_y_hereda_contexto(self):
        html_p1 = """
        <html><body>
          <a href="fe4.htm"><img title="Siguiente" src="s.gif"></a><hr>
          <a Name=a><h2><a href=p0.htm#a>MANUAL DE LOS SIMBOLOS, DEFINICIONES Y DECLARACIONES DE LA IGLESIA</a></h2>
          <a Name=b><h2><a href=p0.htm#b>SIMBOLOS</a></h2>
          <a Name=c><h2><a href=p0.htm#c>CONCILIO VATICANO I (1)</a></h2>
          (1) Nota bibliográfica que debe ignorarse porque precede al primer DS.<br><br>
          <a Name=d><h2><a href=p0.htm#d>Cánones £[sobre la fe católica ] (2)</a></h2>
          <a name=czu><b>3021</b> <b>Dz</b> 1801: Si alguno negare al solo Dios verdadero creador, sea anatema.<br><br>
          <a name=dkk><b>3901</b> Pues debe recordarse la victoria sobre el pecado (<a href=fsf.htm#hk>Gn 3,15</a>).
          <b>Dz</b> 2332 Por eso, la Virgen María fue asunta al cielo.<br><br>
          <a href=feo.htm#deb><img src=LA.gif title=LA></a>
        </body></html>
        """
        estado = {"bloque": "", "documento": "", "subseccion": ""}
        items_p1 = dz.parsear_pagina_denzinger(
            html_p1,
            url_pagina="https://www.clerus.org/bibliaclerusonline/es/ff5.htm",
            estado_contexto=estado,
        )
        self.assertEqual(len(items_p1), 2)
        self.assertEqual(items_p1[0]["numeral_id"], 3021)
        self.assertEqual(items_p1[0]["dz_id"], "1801")
        self.assertTrue(items_p1[0]["texto"].startswith("Si alguno negare"))
        self.assertIn("CONCILIO VATICANO I", items_p1[0]["contexto_jerarquico"])
        self.assertIn("Cánones [sobre la fe católica]", items_p1[0]["contexto_jerarquico"])
        self.assertNotIn("£", items_p1[0]["contexto_jerarquico"])
        # Entrada con DS principal y Dz intercalado en el texto
        self.assertEqual(items_p1[1]["numeral_id"], 3901)
        self.assertEqual(items_p1[1]["dz_id"], "2332")
        self.assertIn("Gn 3,15", items_p1[1]["texto"])
        self.assertIn("asunta al cielo", items_p1[1]["texto"])

        # En una segunda página sin encabezado mayor, se hereda `CONCILIO VATICANO I`
        html_p2 = """
        <html><body><hr>
          <a Name=e><h2><a href=p0.htm#e>2. De la revelación</a></h2>
          <a name=czz><b>3026</b> <b>Dz</b> 1806 Si alguno dijere que Dios no puede ser conocido con certeza, sea anatema.
        </body></html>
        """
        items_p2 = dz.parsear_pagina_denzinger(
            html_p2,
            url_pagina="https://www.clerus.org/bibliaclerusonline/es/ff6.htm",
            estado_contexto=estado,
        )
        self.assertEqual(len(items_p2), 1)
        self.assertIn("CONCILIO VATICANO I", items_p2[0]["contexto_jerarquico"])
        self.assertIn("2. De la revelación", items_p2[0]["contexto_jerarquico"])
        self.assertEqual(
            dz.obtener_siguiente_pagina(html_p1),
            "https://www.clerus.org/bibliaclerusonline/es/fe4.htm",
        )
        self.assertFalse(items_p1[0]["es_proposicion_condenada"])

    def test_proposiciones_condenadas_quedan_marcadas_explicitamente(self):
        html_err = """
        <html><body><hr>
          <a Name=a><h2><a href=p0.htm#a>MARTIN V, 1417-1431</a></h2>
          <a Name=b><h2><a href=p0.htm#b>SESION VIII - Errores de Juan Wicleff</a></h2>
          <a name=x1><b>1156</b> <b>Dz</b> 586 6. Dios debe obedecer al diablo.<br><br>
          <a Name=c><h2><a href=p0.htm#c>SAN PIO X, 1903 -1914</a></h2>
          <a Name=d><h2><a href=p0.htm#d>Juramento contra los errores del modernismo</a></h2>
          <a name=x2><b>3537</b> <b>Dz</b> 2145 Profeso firmemente que Dios puede ser conocido con certeza.<br><br>
          <a Name=e><h2><a href=p0.htm#e>PIO IX, 1846-1878</a></h2>
          <a Name=f><h2><a href=p0.htm#f>§ I. Panteísmo, naturalismo y racionalismo absoluto</a></h2>
          <a name=x3><b>2901</b> <b>Dz</b> 1701 Ningún ente divino supremo existe distinto de este universo.
        </body></html>
        """
        items = dz.parsear_pagina_denzinger(
            html_err,
            url_pagina="https://www.clerus.org/bibliaclerusonline/es/ffk.htm",
        )
        self.assertEqual(len(items), 3)
        # Wicleff -> condenada
        self.assertTrue(items[0]["es_proposicion_condenada"])
        self.assertTrue(items[0]["texto"].startswith("[Proposición condenada —"))
        # Juramento antimodernista -> ortodoxo (NO condenado)
        self.assertFalse(items[1]["es_proposicion_condenada"])
        self.assertFalse(items[1]["texto"].startswith("[Proposición condenada"))
        # Syllabus § I -> condenada
        self.assertTrue(items[2]["es_proposicion_condenada"])

    def test_subdivision_multi_dz_en_bloques_muy_extensos(self):
        bloque_a = "Primera parte de la encíclica sobre el agnosticismo modernista. " * 25
        bloque_b = "Segunda parte de la encíclica sobre la inmanencia vital. " * 25
        html_multi = f"""
        <html><body><hr>
          <a Name=a><h2><a href=p0.htm#a>SAN PIO X, 1903 -1914</a></h2>
          <a Name=b><h2><a href=p0.htm#b>De las falsas doctrinas de los modernistas</a></h2>
          <a name=z1><b>3500</b> <b>Dz</b> 2102 {bloque_a}<br><br><b>Dz</b> 2103 {bloque_b}
        </body></html>
        """
        items = dz.parsear_pagina_denzinger(
            html_multi,
            url_pagina="https://www.clerus.org/bibliaclerusonline/es/fgg.htm",
        )
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["numeral_id"], "3500 (Dz 2102)")
        self.assertEqual(items[1]["numeral_id"], "3500 (Dz 2103)")
        self.assertEqual(items[0]["dz_id"], "2102")
        self.assertEqual(items[1]["dz_id"], "2103")

    def test_rescata_bloques_dz_independientes_sin_ancla_ds(self):
        html_dz_solo = """
        <html><body><hr>
          <a Name=a><h2><a href=p0.htm#a>SIMBOLOS</a></h2>
          <a Name=b><h2><a href=p0.htm#b>Forma oriental del Símbolo Apostólico</a></h2>
          Nota bibliográfica previa sin Dz.<br><br>
          <b>Dz</b> 9 1. Creemos en un solo Dios Padre omnipotente, creador del cielo y de la tierra.<br><br>
          <b>Dz</b> 15 Creemos en un solo Señor Jesucristo, Hijo unigénito de Dios.
        </body></html>
        """
        items = dz.parsear_pagina_denzinger(
            html_dz_solo,
            url_pagina="https://www.clerus.org/bibliaclerusonline/es/fe3.htm",
        )
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["numeral_id"], "Dz 9")
        self.assertEqual(items[1]["numeral_id"], "Dz 15")
        self.assertIn("Creemos en un solo Dios", items[0]["texto"])
        self.assertEqual(
            chromaDB._normalizar_cita({"tipo_corpus": "corpus_denzinger", "id_norma": "Dz 9", "contexto_jerarquico": "Denzinger > SIMBOLOS", "fuente": "Denzinger"}),
            "Denzinger, Dz 9",
        )


# =====================================================================
# 3. SCRAPER SUMA TEOLÓGICA (hjg.com.ar/sumat/)
# =====================================================================
class TestScraperSumaTeologica(unittest.TestCase):
    def test_parsear_indice_parte_reconstruye_tratados(self):
        html_idx = """
        <html><body>
          <ul id="cuestiones">
            <li>&bull; <b>Dios</b>
              <ul>
                <li>&bull; <b>Dios uno</b>
                  <ul>
                    <li><a href="c2.html">Cuestión 2: Existencia de Dios</a></li>
                  </ul>
                </li>
              </ul>
            </li>
            <li>&bull; <b>La ciencia teológica</b>
              <ul>
                <li><a href="c1.html">Cuestión 1: Naturaleza de la doctrina sagrada</a></li>
              </ul>
            </li>
          </ul>
        </body></html>
        """
        cuestiones = sumat.parsear_indice_parte(html_idx, "a", "I", "Parte I (Prima)")
        self.assertEqual([c["cuestion"] for c in cuestiones], [1, 2])
        self.assertEqual(cuestiones[1]["tratado"], "Dios > Dios uno")
        self.assertEqual(cuestiones[1]["titulo_cuestion"], "Existencia de Dios")
        self.assertEqual(cuestiones[1]["url"], "https://hjg.com.ar/sumat/a/c2.html")

    def test_parsear_cuestion_aisla_objeciones_del_texto_rag(self):
        html_q = """
        <html><body>
          <div class="qtit">Sobre la existencia de Dios</div>
          <div id="arts">
            <div class="art" id="a3">
              <div id="a3tit" class="atit">
                <span class="artn">Artículo <b>3</b>:</span> ¿Existe o no existe Dios?
                <span class="lat"><a href="#">lat</a></span>
              </div>
              <div id="a3o0" class="ao ed"><b>Objeciones</b> por las que parece que Dios no existe:</div>
              <div id="a3o1" class="ao ed"><b>1.</b> Si uno de los contrarios es infinito, el otro queda totalmente anulado.</div>
              <div id="a3sedc" class="asedc ed"><b>Contra esto:</b> está lo que se dice en Éxodo 3,14: Yo soy el que soy.</div>
              <div id="a3resp" class="aresp ed"><b>Respondo:</b> La existencia de Dios puede ser probada
              de cinco maneras distintas.</div>
              <div id="a3ado0" class="aado ed"><b>A las objeciones:</b></div>
              <div id="a3ado1" class="aado ed"><b>1.</b> Dios permite el mal para sacar de él un bien mayor.</div>
            </div>
          </div>
        </body></html>
        """
        arts = sumat.parsear_cuestion_suma(
            html_q,
            url="https://hjg.com.ar/sumat/a/c2.html",
            sigla_parte="I",
            nombre_parte="Parte I (Prima)",
            cuestion=2,
            tratado="Dios > Dios uno",
        )
        self.assertEqual(len(arts), 1)
        art = arts[0]
        self.assertEqual(art["numeral_id"], "I, q. 2, a. 3")
        self.assertEqual(art["url_origen"], "https://hjg.com.ar/sumat/a/c2.html#a3")
        # Regla crítica: las Objeciones NO deben estar en `texto`, sino en `objeciones`
        self.assertNotIn("parece que Dios no existe", art["texto"])
        self.assertNotIn("totalmente anulado", art["texto"])
        self.assertIn("parece que Dios no existe", art["objeciones"])
        self.assertIn("totalmente anulado", art["objeciones"])
        # En `texto` sí van título, Respondo (PRIMERO tras título), Contra esto y Respuestas
        self.assertIn("Artículo 3: ¿Existe o no existe Dios?", art["texto"])
        self.assertIn("Yo soy el que soy", art["texto"])
        self.assertIn("probada de cinco maneras distintas", art["texto"])
        self.assertIn("sacar de él un bien mayor", art["texto"])
        self.assertLess(art["texto"].index("Respondo:"), art["texto"].index("Contra esto:"))
        self.assertLess(art["texto"].index("Contra esto:"), art["texto"].index("A las objeciones:"))
        self.assertNotIn("\n", art["texto"])
        self.assertNotIn(" lat", art["texto"])

    def test_parsear_suplemento_1883_separa_objeciones_y_maneja_articulo_unico(self):
        muestra_supl = """
        PORTADA 1883

        CUESTION PRIMERA.

        De las partes de la penitencia en especial y primeramente de la contricion.

        ARTÍCULO I. — ¿La contricion es el dolor por los pecados?

        1.º Parece que la contricion no es dolor por los pecados cometidos contra Dios.

        Por el contrario, dice el Salmo 50 que el corazon contrito Dios no lo desprecia.

        Conclusion. La contricion es verdadero dolor por el pecado cometido.

        Responderemos, que el principio de la penitencia requiere verdadero arrepenti-
        miento interior del alma.

        Al argumento 1.º dirémos que el dolor espiritual supera todo pesar sensible.

        CUESTION II.

        De los impedimentos del matrimonio.

        ARTÍCULO ÚNICO. — ¿Se asignan convenientemente impedimentos al matrimonio?

        1.º Parece que no deben asignarse impedimentos al sacramento del matrimonio.

        Por el contrario, la Iglesia determina los impedimentos para custodiar el vínculo.

        Conclusion. Se asignan convenientemente impedimentos al matrimonio.

        Responderemos, que el matrimonio como contrato y sacramento exige validez jurídica.

        Al argumento 1.º dirémos que los impedimentos protegen el bien de los esposos.

        APÉNDICE
        Texto del apéndice fuera de las 99 cuestiones.
        """
        arts = sumat.parsear_suplemento_texto(muestra_supl, url_origen="https://archive.org/supl.txt")
        self.assertEqual(len(arts), 2)
        self.assertEqual(arts[0]["numeral_id"], "Supl., q. 1, a. 1")
        self.assertEqual(arts[1]["numeral_id"], "Supl., q. 2, a. 1")
        self.assertIn("arrepentimiento interior", arts[0]["texto"])
        self.assertNotIn("no es dolor por los pecados", arts[0]["texto"])
        self.assertIn("no es dolor por los pecados", arts[0]["objeciones"])
        self.assertLess(arts[0]["texto"].index("Conclusion."), arts[0]["texto"].index("Por el contrario"))
        self.assertEqual(
            chromaDB._normalizar_cita({"tipo_corpus": "corpus_suma_teologica", "id_norma": "Supl., q. 1, a. 1", "contexto_jerarquico": arts[0]["contexto_jerarquico"], "fuente": "Suma Teológica - Santo Tomás de Aquino"}),
            "Suma Teológica, Supl., q. 1, a. 1",
        )


# =====================================================================
# 4. INTEGRACIÓN CON CLASIFICADOR, TESAURO Y CHROMADB
# =====================================================================
class TestIntegracionClasificadorYChroma(unittest.TestCase):
    def test_autoridad_y_categorias_de_los_tres_nuevos_corpus(self):
        # Denzinger: 0.85
        [dz_sac, dz_dog] = _clasificar_temp(
            "Denzinger - Símbolos, Definiciones y Declaraciones de la Iglesia",
            [
                {"numeral_id": 1600, "contexto_jerarquico": "Denzinger > CONCILIO DE TRENTO > De los sacramentos y el bautismo", "texto": "t", "url_origen": "u"},
                {"numeral_id": 3021, "contexto_jerarquico": "Denzinger > CONCILIO VATICANO I > 1. De Dios creador", "texto": "t", "url_origen": "u"},
            ],
        )
        self.assertEqual((dz_sac["nivel_autoridad"], dz_sac["categoria"]), (0.85, "Sacramentos y Liturgia"))
        self.assertEqual((dz_dog["nivel_autoridad"], dz_dog["categoria"]), (0.85, "Teología Dogmática y Moral"))

        # DDF: 0.70 (magisterio universal) y 0.55 (actos particulares / comunicados)
        [ddf_penal, ddf_soc, ddf_dog, ddf_part, ddf_com] = _clasificar_temp(
            "Dicasterio para la Doctrina de la Fe",
            [
                {"numeral_id": 1, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Declaración > Normas sobre delitos más graves", "texto": "t", "url_origen": "u"},
                {"numeral_id": 2, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Declaración > Dignitas infinita sobre la dignidad humana", "texto": "t", "url_origen": "u"},
                {"numeral_id": 3, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Nota doctrinal > Mater Populi fidelis", "texto": "t", "url_origen": "u"},
                {"numeral_id": 4, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Carta > Carta al Obispo de Trivento sobre presuntos fenómenos", "texto": "t", "url_origen": "u"},
                {"numeral_id": 5, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Comunicado > Comunicado sobre los escritos de María Valtorta", "texto": "t", "url_origen": "u"},
            ],
        )
        self.assertEqual((ddf_penal["nivel_autoridad"], ddf_penal["categoria"]), (0.70, "Derecho Penal Eclesiástico"))
        self.assertEqual((ddf_soc["nivel_autoridad"], ddf_soc["categoria"]), (0.70, "Doctrina Social y Política"))
        self.assertEqual((ddf_dog["nivel_autoridad"], ddf_dog["categoria"]), (0.70, "Teología Dogmática y Moral"))
        self.assertEqual(ddf_part["nivel_autoridad"], 0.55)
        self.assertEqual(ddf_com["nivel_autoridad"], 0.55)

        # Suma Teológica: 0.55
        [st_sac, st_soc, st_dog] = _clasificar_temp(
            "Suma Teológica - Santo Tomás de Aquino",
            [
                {"numeral_id": "III, q. 66, a. 1", "contexto_jerarquico": "Suma Teológica > Parte III > Los sacramentos > Bautismo", "texto": "t", "url_origen": "u"},
                {"numeral_id": "II-II, q. 58, a. 1", "contexto_jerarquico": "Suma Teológica > Parte II-II > Justicia > Cuestión 58", "texto": "t", "url_origen": "u"},
                {"numeral_id": "I, q. 2, a. 3", "contexto_jerarquico": "Suma Teológica > Parte I > Dios > Existencia de Dios", "texto": "t", "url_origen": "u"},
            ],
        )
        self.assertEqual((st_sac["nivel_autoridad"], st_sac["categoria"]), (0.55, "Sacramentos y Liturgia"))
        self.assertEqual((st_soc["nivel_autoridad"], st_soc["categoria"]), (0.55, "Doctrina Social y Política"))
        self.assertEqual((st_dog["nivel_autoridad"], st_dog["categoria"]), (0.55, "Teología Dogmática y Moral"))

    def test_normalizar_item_y_citas_en_chromadb(self):
        casos = [
            (
                "corpus_denzinger",
                "Denzinger - Símbolos, Definiciones y Declaraciones de la Iglesia",
                {"numeral_id": 3021, "contexto_jerarquico": "Denzinger > CONCILIO VATICANO I", "categoria": "Teología Dogmática y Moral", "nivel_autoridad": 0.85, "es_proposicion_condenada": False, "texto": "Si alguno...", "url_origen": "https://clerus.org/ff5.htm#czu"},
                "Denzinger, DS 3021",
            ),
            (
                "corpus_suma_teologica",
                "Suma Teológica - Santo Tomás de Aquino",
                {"numeral_id": "I, q. 2, a. 3", "contexto_jerarquico": "Suma Teológica > Parte I (Prima) > Dios", "categoria": "Teología Dogmática y Moral", "nivel_autoridad": 0.55, "texto": "Respondo...", "objeciones": "Obj...", "url_origen": "https://hjg.com.ar/sumat/a/c2.html#a3"},
                "Suma Teológica, I, q. 2, a. 3",
            ),
            (
                "corpus_ddf",
                "Dicasterio para la Doctrina de la Fe",
                {"numeral_id": 1, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Declaración > Dominus Iesus", "categoria": "Teología Dogmática y Moral", "nivel_autoridad": 0.70, "texto": "El Señor Jesús...", "url_origen": "https://vatican.va/dominus_sp.html"},
                "DDF, Dominus Iesus, numeral 1",
            ),
            (
                "corpus_ddf",
                "Dicasterio para la Doctrina de la Fe",
                {"numeral_id": 0, "contexto_jerarquico": "Dicasterio para la Doctrina de la Fe > Declaración > Gravis vulneris", "categoria": "Jerarquía y Gobierno Eclesiástico", "nivel_autoridad": 0.70, "texto": "En relación...", "url_origen": "https://vatican.va/gravis.html"},
                "DDF, Gravis vulneris, preámbulo",
            ),
        ]
        for tipo, fuente, item, cita_esperada in casos:
            with self.subTest(tipo=tipo, cita=cita_esperada):
                ids, docs, metas = chromaDB._normalizar_item([item], tipo, fuente)
                self.assertEqual(ids, [f"{tipo}:0000"])
                self.assertEqual(docs, [item["texto"]])
                # ChromaDB no acepta valores None en metadatos y marca es_proposicion_condenada en todos los corpus
                self.assertTrue(all(v is not None for v in metas[0].values()))
                self.assertIn("es_proposicion_condenada", metas[0])
                self.assertEqual(metas[0]["es_proposicion_condenada"], bool(item.get("es_proposicion_condenada", False)))
                self.assertEqual(chromaDB._normalizar_cita(metas[0]), cita_esperada)

    def test_consultar_excluye_proposiciones_condenadas_por_defecto(self):
        from unittest import mock

        capturado = {}

        class _FakeCol:
            def count(self):
                return 10

            def query(self, **kwargs):
                capturado["where"] = kwargs["where"]
                return {
                    "ids": [["corpus_suma_teologica:0001"]],
                    "metadatas": [[{
                        "contexto_jerarquico": "Suma Teológica > Suplemento > Purgatorio",
                        "fuente": "Suma Teológica",
                        "id_norma": "Supl., q. 71, a. 2",
                        "tipo_corpus": "corpus_suma_teologica",
                        "categoria": "Teología Dogmática y Moral",
                        "nivel_autoridad": 0.55,
                        "es_proposicion_condenada": False,
                    }]],
                    "documents": [["Los sufragios aprovechan a las almas del purgatorio."]],
                    "distances": [[0.2]],
                }

        with mock.patch.object(chromaDB, "get_coleccion", return_value=_FakeCol()):
            res = chromaDB.consultar("sufragios por las almas del purgatorio")
            self.assertEqual(capturado["where"], {"es_proposicion_condenada": False})
            self.assertFalse(res[0]["es_proposicion_condenada"])

            # Con incluir_condenadas=True no se añade filtro
            chromaDB.consultar("errores de lutero", incluir_condenadas=True)
            self.assertIsNone(capturado["where"])

            # Con filtro explícito por categoría se combina con $and
            chromaDB.consultar("purgatorio", where={"categoria": "Teología Dogmática y Moral"})
            self.assertEqual(
                capturado["where"],
                {"$and": [{"categoria": "Teología Dogmática y Moral"}, {"es_proposicion_condenada": False}]},
            )

            # Con where explícito es_proposicion_condenada=True se respeta tal cual
            chromaDB.consultar("errores de lutero", where={"es_proposicion_condenada": True})
            self.assertEqual(capturado["where"], {"es_proposicion_condenada": True})

    def test_tesauro_tools_lee_las_categorias_actualizadas(self):
        cats = categorias_del_clasificador()
        self.assertIsNotNone(cats)
        self.assertIn("Teología Dogmática y Moral", cats)
        self.assertIn("Sacramentos y Liturgia", cats)
        self.assertIn("Derecho Penal Eclesiástico", cats)


if __name__ == "__main__":
    unittest.main()
