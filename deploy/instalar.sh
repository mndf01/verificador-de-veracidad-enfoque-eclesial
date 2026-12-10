#!/usr/bin/env bash
# Instalación del verificador en un servidor o contenedor Incus (sin Docker).
#
#   bash deploy/instalar.sh
#
# Crea el entorno virtual, instala torch CPU y las versiones EXACTAS del lock,
# y deja el proyecto instalado en modo editable. Es idempotente: se puede
# re-ejecutar sin romper nada.
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"

PY="${PYTHON_BIN:-python3}"
echo "▶ Proyecto: $RAIZ"
echo "▶ Python  : $($PY --version)"

# 1. Entorno virtual
if [ ! -d ".venv" ]; then
    echo "▶ Creando .venv"
    "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# 2. torch CPU primero (evita descargar la variante CUDA, ~2 GB)
if ! python -c "import torch" 2>/dev/null; then
    echo "▶ Instalando torch (CPU)"
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cpu
else
    echo "▶ torch ya presente: $(python -c 'import torch; print(torch.__version__)')"
fi

# 3. Dependencias con versiones fijadas (las que pasan los tests)
echo "▶ Instalando requirements.lock.txt"
pip install -r requirements.lock.txt

# 4. Proyecto en modo editable (entry point `verificador`)
pip install -e . --no-deps

# 5. Comprobación
echo "▶ Comprobando el motor"
python -c "
import chromadb, fastapi, sentence_transformers, sklearn
print('  chromadb', chromadb.__version__)
print('  fastapi ', fastapi.__version__)
print('  ok')
"

cat <<'EOF'

✓ Instalación terminada.

Siguientes pasos:
  1. Crear el archivo de entorno:
       cp .env.example .env && nano .env
     (poner TYPESAFE_API_KEY y VV_CORS_ORIGINS)

  2. Arrancar a mano para probar:
       set -a && . ./.env && set +a
       .venv/bin/uvicorn src.api.servidor:app --host 0.0.0.0 --port 8000

  3. En producción, usar systemd:
       sudo cp deploy/verificador.service /etc/systemd/system/
       sudo systemctl daemon-reload
       sudo systemctl enable --now verificador
       systemctl status verificador

  El panel queda en  http://<servidor>:8000/panel/
  La salud, en       http://<servidor>:8000/health
EOF
