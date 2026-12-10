"""Panel de administración del verificador (usuarios, documentos, telemetría).

Módulos:
  * `basedatos`      — SQLite (usuarios, sesiones, documentos, telemetría, config).
  * `auth`           — hash scrypt + sesiones opacas de token.
  * `config_runtime` — ajustes en caliente (hoy: encendido/apagado de JEV).
  * `telemetria`     — registro y estadísticas de uso.
  * `corpus_admin`   — colección ChromaDB separada del corpus base.
  * `ingesta`        — PDF con texto, URL puntual y crawl acotado.
  * `documentos`     — servicio de alta/listado/baja.
"""
