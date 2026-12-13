#!/usr/bin/env bash
# Empaqueta la extensión en un .zip listo para distribuir (Chrome Web Store o
# entrega manual). El manifiesto del zip queda en la raíz, como exige Chrome.
#
#   bash extension/empaquetar.sh
#
# Salida: dist/verificador-extension-v<version>.zip
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$RAIZ/extension"
DESTINO="$RAIZ/dist"
mkdir -p "$DESTINO"

PY="python3"
[ -x "$RAIZ/.venv/bin/python" ] && PY="$RAIZ/.venv/bin/python"

"$PY" - "$EXT" "$DESTINO" <<'PY'
import json
import sys
import zipfile
from pathlib import Path

ext = Path(sys.argv[1])
destino = Path(sys.argv[2])
version = json.loads((ext / "manifest.json").read_text(encoding="utf-8"))["version"]
zip_path = destino / f"verificador-extension-v{version}.zip"

# Solo lo que Chrome debe cargar: nada de scripts de empaquetado ni docs.
excluir = {"empaquetar.sh", "README.md"}
archivos = [
    p for p in ext.rglob("*")
    if p.is_file() and p.name not in excluir and "__pycache__" not in p.parts
]

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(archivos):
        z.write(p, p.relative_to(ext).as_posix())

print(f"✓ {zip_path}  ({len(archivos)} archivos, v{version})")
PY
