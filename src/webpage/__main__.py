"""`python -m src.webpage` — levanta la interfaz web del verificador."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="verificador web",
        description="Interfaz web (chat) para probar el modelo de veracidad.",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Dirección de escucha (por defecto 127.0.0.1).")
    ap.add_argument("--port", type=int, default=8000, help="Puerto (por defecto 8000).")
    ap.add_argument("--recargar", action="store_true", help="Recarga automática al editar el código (desarrollo).")
    args = ap.parse_args(argv)
    return ejecutar_web(args.host, args.port, args.recargar)


def ejecutar_web(host: str = "127.0.0.1", port: int = 8000, recargar: bool = False) -> int:
    import uvicorn

    print(f"Verificador web en http://{host}:{port}  (Ctrl+C para detener)")
    uvicorn.run("src.webpage.app:app", host=host, port=port, reload=recargar,
                reload_dirs=["src"] if recargar else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
