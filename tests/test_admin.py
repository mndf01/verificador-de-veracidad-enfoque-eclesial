"""Tests del panel de administración (auth, config runtime, telemetría, documentos y API).

Usan una base SQLite temporal (`tempfile`) para no tocar `data/admin/admin.db`, y
dobles para la ingesta y el índice vectorial (sin red ni Chroma reales).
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

from src.admin import auth, basedatos, config_runtime, documentos, telemetria  # noqa: E402


class _BaseTempDB(unittest.TestCase):
    """Redirige la base SQLite a un archivo temporal por test."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._db = _P(self._tmp.name) / "admin.db"
        self._patch = mock.patch.object(basedatos, "ruta_db", return_value=self._db)
        self._patch.start()
        basedatos.init_db()

    def tearDown(self):
        self._patch.stop()
        self._tmp.cleanup()


class TestAuth(_BaseTempDB):

    def test_crear_y_verificar(self):
        u = auth.crear_usuario("admin", "contraseña-larga")
        self.assertEqual(u["usuario"], "admin")
        ok = auth.verificar_credenciales("admin", "contraseña-larga")
        self.assertEqual(ok["id"], u["id"])

    def test_password_corta_rechazada(self):
        with self.assertRaises(auth.ErrorAuth):
            auth.crear_usuario("admin", "corta")

    def test_usuario_duplicado(self):
        auth.crear_usuario("admin", "contraseña-larga")
        with self.assertRaises(auth.ErrorAuth):
            auth.crear_usuario("admin", "otra-contraseña")

    def test_password_incorrecta(self):
        auth.crear_usuario("admin", "contraseña-larga")
        with self.assertRaises(auth.ErrorAuth):
            auth.verificar_credenciales("admin", "malísima")

    def test_sesion_y_cierre(self):
        u = auth.crear_usuario("admin", "contraseña-larga")
        token = auth.abrir_sesion(u["id"])
        self.assertEqual(auth.usuario_de_token(token)["usuario"], "admin")
        auth.cerrar_sesion(token)
        self.assertIsNone(auth.usuario_de_token(token))

    def test_token_invalido(self):
        self.assertIsNone(auth.usuario_de_token("no-existe"))

    def test_hash_no_es_texto_plano(self):
        auth.crear_usuario("admin", "contraseña-larga")
        with basedatos.conexion() as con:
            fila = con.execute("SELECT hash, salt FROM usuarios").fetchone()
        self.assertNotEqual(fila["hash"], "contraseña-larga")
        self.assertEqual(len(fila["hash"]), 64)   # scrypt dklen=32 → 64 hex


class TestConfigRuntime(_BaseTempDB):

    def test_override_jev(self):
        self.assertIsNone(config_runtime.jev_activo())
        config_runtime.fijar_jev(False)
        self.assertIs(False, config_runtime.jev_activo())
        config_runtime.fijar_jev(True)
        self.assertIs(True, config_runtime.jev_activo())


class TestTelemetria(_BaseTempDB):

    def test_registrar_y_estadisticas(self):
        telemetria.registrar("proximo", 0.9, "url", True, 123, ok=True)
        telemetria.registrar("distante", 0.6, "premisa", False, 200, ok=True)
        telemetria.registrar(None, None, "url", False, 50, ok=False)
        e = telemetria.estadisticas()
        self.assertEqual(e["total_evaluaciones"], 3)
        self.assertEqual(e["errores"], 1)
        self.assertAlmostEqual(e["tasa_error"], 1 / 3, places=3)
        self.assertEqual(e["evaluaciones_con_jev"], 1)
        self.assertEqual(len(telemetria.ultimas(2)), 2)


class TestDocumentos(_BaseTempDB):

    def test_nivel_invalido(self):
        with self.assertRaises(documentos.ErrorDocumento):
            documentos.alta_pdf(b"%PDF-1.4", "x.pdf", 0.42)

    def test_url_invalida(self):
        with self.assertRaises(documentos.ErrorDocumento):
            documentos.alta_url("ftp://algo", 0.33)

    def test_alta_pdf_indexa(self):
        fake = mock.Mock(nombre="doc.pdf", origen="doc.pdf", tipo="pdf",
                         fragmentos=[{"texto": "a"}, {"texto": "b"}],
                         esquema="ventanas", advertencias=[])
        with mock.patch.object(documentos.ingesta, "ingerir_pdf", return_value=fake), \
             mock.patch.object(documentos.corpus_admin, "indexar_documento", return_value=2), \
             mock.patch.object(documentos, "_dir_pdf", return_value=_P(self._tmp.name)):
            fila = documentos.alta_pdf(b"%PDF-1.4", "doc.pdf", 0.55, "Catequesis", "admin")
        self.assertEqual(fila["estado"], "ok")
        self.assertEqual(fila["fragmentos"], 2)
        self.assertEqual(len(documentos.listar()), 1)

    def _alta_pdf(self, nombre):
        fake = mock.Mock(nombre=nombre, tipo="pdf", fragmentos=[{"texto": "a"}], advertencias=[])
        with mock.patch.object(documentos.ingesta, "ingerir_pdf", return_value=fake) as ingerir, \
             mock.patch.object(documentos.corpus_admin, "indexar_documento", return_value=1):
            fila = documentos.alta_pdf(b"%PDF-1.4", nombre, 0.33)
        return fila, ingerir.call_args.args[1]

    def test_pdf_no_sale_de_su_carpeta(self):
        carpeta = _P(self._tmp.name) / "a" / "pdf"
        carpeta.mkdir(parents=True)
        with mock.patch.object(documentos, "_dir_pdf", return_value=carpeta):
            for nombre in ("../../fuera.pdf", "..\\..\\fuera.pdf"):
                fila, limpio = self._alta_pdf(nombre)
                self.assertEqual(limpio, "fuera.pdf")
                self.assertEqual(_P(fila["origen"]).parent, carpeta)

    def test_pdf_mismo_nombre_no_se_pisan(self):
        with mock.patch.object(documentos, "_dir_pdf", return_value=_P(self._tmp.name)), \
             mock.patch.object(documentos.corpus_admin, "eliminar_documento"):
            a, _ = self._alta_pdf("norma.pdf")
            b, _ = self._alta_pdf("norma.pdf")
            self.assertNotEqual(a["origen"], b["origen"])
            documentos.eliminar(a["id"])
            self.assertFalse(_P(a["origen"]).exists())
            self.assertTrue(_P(b["origen"]).exists())

    def test_eliminar_respeta_archivo_compartido_o_externo(self):
        """Altas antiguas: el archivo podía compartirse o quedar fuera de la carpeta."""
        carpeta = _P(self._tmp.name) / "pdf"
        carpeta.mkdir()
        comun, externo = carpeta / "norma.pdf", _P(self._tmp.name) / "externo.pdf"
        comun.write_bytes(b"x")
        externo.write_bytes(b"x")
        basedatos.init_db()
        ids = [documentos._registrar(documentos._fila_doc(0, "n", "pdf", str(o), 0.33, "c", 1, "ok", "", ""))
               for o in (comun, comun, externo)]
        with mock.patch.object(documentos, "_dir_pdf", return_value=carpeta), \
             mock.patch.object(documentos.corpus_admin, "eliminar_documento"):
            documentos.eliminar(ids[0])
            self.assertTrue(comun.exists())
            documentos.eliminar(ids[1])
            self.assertFalse(comun.exists())
            documentos.eliminar(ids[2])
            self.assertTrue(externo.exists())

    def test_alta_url_y_eliminar(self):
        fake = mock.Mock(nombre="pagina", origen="https://x.org/a", tipo="url",
                         fragmentos=[{"texto": "a"}], esquema="ventanas", advertencias=[])
        with mock.patch.object(documentos.ingesta, "ingerir_url", return_value=fake), \
             mock.patch.object(documentos.corpus_admin, "indexar_documento", return_value=1):
            filas = documentos.alta_url("https://x.org/a", 0.70, None, "admin")
        self.assertEqual(filas[0]["estado"], "ok")
        doc_id = filas[0]["id"]

        with mock.patch.object(documentos.corpus_admin, "eliminar_documento") as borrar:
            self.assertTrue(documentos.eliminar(doc_id))
            borrar.assert_called_once_with(doc_id)
        self.assertEqual(documentos.listar(), [])

    def test_eliminar_inexistente(self):
        self.assertFalse(documentos.eliminar(999))


class TestAPIPanel(_BaseTempDB):

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from src.api.servidor import app
        cls.client = TestClient(app)

    def _registrar(self, usuario="admin", password="contraseña-larga"):
        return self.client.post("/auth/register", json={"usuario": usuario, "password": password})

    def test_primer_usuario_libre_y_login(self):
        r = self._registrar()
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["primer_usuario"])

        login = self.client.post("/auth/login", json={"usuario": "admin", "password": "contraseña-larga"})
        self.assertEqual(login.status_code, 200)
        self.assertIn("token", login.json())

    def test_endpoint_protegido_sin_token(self):
        r = self.client.get("/admin/documentos")
        self.assertEqual(r.status_code, 401)

    def test_flujo_completo_admin(self):
        self._registrar()
        login = self.client.post("/auth/login", json={"usuario": "admin", "password": "contraseña-larga"}).json()
        h = {"Authorization": "Bearer " + login["token"]}

        self.assertEqual(self.client.get("/auth/me", headers=h).status_code, 200)
        self.assertEqual(self.client.get("/admin/documentos", headers=h).status_code, 200)
        self.assertEqual(self.client.get("/admin/usuarios", headers=h).status_code, 200)

        # Toggle JEV
        r = self.client.post("/admin/config", json={"jev_habilitado": False}, headers=h)
        self.assertEqual(r.status_code, 200)
        self.assertIs(False, self.client.get("/admin/config", headers=h).json()["config"]["jev_habilitado"])

        # Telemetría
        r = self.client.get("/admin/telemetria", headers=h)
        self.assertEqual(r.status_code, 200)
        self.assertIn("estadisticas", r.json())

        # Logout invalida el token
        self.client.post("/auth/logout", headers=h)
        self.assertEqual(self.client.get("/auth/me", headers=h).status_code, 401)

    def test_segundo_usuario_requiere_token(self):
        self._registrar("admin", "contraseña-larga")
        r = self.client.post("/auth/register", json={"usuario": "otro", "password": "contraseña-larga"})
        self.assertEqual(r.status_code, 403)

    def test_registrar_documento_url_con_mock(self):
        self._registrar()
        login = self.client.post("/auth/login", json={"usuario": "admin", "password": "contraseña-larga"}).json()
        h = {"Authorization": "Bearer " + login["token"]}
        fila = {"id": 1, "nombre": "p", "tipo": "url", "origen": "https://x.org",
                "nivel_autoridad": 0.33, "categoria": "c", "fragmentos": 3,
                "estado": "ok", "detalle": "", "creado_por": "admin", "creado_en": ""}
        with mock.patch("src.api.servidor.documentos.alta_url", return_value=[fila]):
            r = self.client.post("/admin/documentos/url", json={"url": "https://x.org"}, headers=h)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
