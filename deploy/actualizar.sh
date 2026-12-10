#!/usr/bin/env bash
# Actualización segura en el servidor: git pull + dependencias + reinicio.
#
#   bash deploy/actualizar.sh
#
# Solo reinstala dependencias si cambió el lock; si el servicio no queda sano
# después del reinicio, muestra cómo volver atrás.
set -euo pipefail

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"
SERVICIO="${SERVICIO:-verificador}"
ANTES="$(git rev-parse --short HEAD)"
LOCK_ANTES="$(sha256sum requirements.lock.txt 2>/dev/null || md5 -q requirements.lock.txt 2>/dev/null || echo)";

echo "▶ Revisión actual: $ANTES"
git pull --ff-only
DESPUES="$(git rev-parse --short HEAD)"

if [ "$ANTES" = "$DESPUES" ]; then
    echo "▶ No hay cambios en el repositorio."
fi

# shellcheck disable=SC1091
source .venv/bin/activate

LOCK_AHORA="$(sha256sum requirements.lock.txt 2>/dev/null || md5 -q requirements.lock.txt 2>/dev/null || echo)"
if [ "$LOCK_ANTES" != "$LOCK_AHORA" ]; then
    echo "▶ Cambió requirements.lock.txt: reinstalando dependencias"
    pip install -r requirements.lock.txt
else
    echo "▶ Dependencias sin cambios (se omite reinstalar)"
fi

# El código cambió: re-registrar el paquete editable
pip install -e . --no-deps >/dev/null

echo "▶ Reiniciando servicio $SERVICIO"
sudo systemctl restart "$SERVICIO" || { echo "✖ No se pudo reiniciar. ¿Existe la unidad $SERVICIO?"; exit 1; }

echo "▶ Esperando a que levante…"
for i in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
        echo "✓ Servicio sano en la revisión $DESPUES"
        exit 0
    fi
    sleep 2
done

echo "✖ El servicio no respondió en 60 s."
cat <<EOF

Para volver a la versión anterior:
    git checkout $ANTES
    .venv/bin/pip install -e . --no-deps
    sudo systemctl restart $SERVICIO

Si el problema son las dependencias, revisar: journalctl -u $SERVICIO -n 80
EOF
exit 1
