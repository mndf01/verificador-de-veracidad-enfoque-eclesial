# INSTALACIÓN — Runbook para el agente

Instrucciones para que un agente instale el **Verificador de Veracidad** dentro de
un contenedor Incus (o un servidor limpio), sin Docker.

**Contrato de éxito:** al terminar, `curl -s http://127.0.0.1:8000/health` debe
devolver `"ok":true`, `"modelo_rf":true` y el corpus con **2965** fragmentos.

> Ejecutar los pasos **en orden**. Cada paso tiene una verificación: si falla, ir
> al playbook de errores (§9) antes de continuar. No inventar rutas ni versiones.

---

## 0. Preflight (obligatorio, 30 segundos)

```bash
python3 --version
```

| Comprobación | Requisito | Acción si falla |
|---|---|---|
| Python | **≥ 3.12** | Usar imagen `images:ubuntu/24.04` o `images/debian/13`. **Debian 12 trae 3.11 y NO sirve.** |
| RAM libre | ≥ 2 GB | Si hay menos, subir el límite del contenedor. |
| Disco libre | ≥ 5 GB | El venv + torch ≈ 2,5 GB; el corpus ≈ 1 GB. |
| Salida a internet | sí | Hace falta para clonar, instalar y una vez para descargar el corpus. |

Verificar RAM y disco:

```bash
free -h | awk 'NR<=2'
df -h / | tail -1
```

**Puerta:** si `python3 --version` es menor que 3.12, detenerse y reportar. No
intentar arreglarlo con `apt install python3` (instala la del sistema, que es la
misma vieja).

---

## 1. Dependencias del sistema

```bash
apt update
apt install -y python3 python3-venv python3-pip git curl ca-certificates build-essential
```

**Verificación:**

```bash
python3 --version          # >= 3.12
git --version && curl --version | head -1
```

---

## 2. Clonar el repositorio

```bash
sudo adduser --system --group --home /opt/verificador verificador
sudo -u verificador git clone https://github.com/mndf01/verificador-de-veracidad-enfoque-eclesial.git /opt/verificador
cd /opt/verificador
git log --oneline -1
```

**Verificación:** existe `/opt/verificador/pyproject.toml` y
`/opt/verificador/deploy/instalar.sh`.

---

## 3. Instalar (venv + torch CPU + versiones fijadas)

```bash
cd /opt/verificador
sudo -u verificador bash deploy/instalar.sh
```

Qué hace el script (no hace falta repetirlo a mano):

1. crea `.venv`;
2. instala **torch CPU** desde el índice de PyTorch (evita la variante CUDA de ~2 GB);
3. instala `requirements.lock.txt` (versiones **exactas** que pasan los 254 tests);
4. `pip install -e . --no-deps`;
5. imprime versiones de `chromadb` y `fastapi`.

**Verificación:**

```bash
cd /opt/verificador
sudo -u verificador .venv/bin/python -c "import chromadb, fastapi, torch, sentence_transformers; print('deps ok')"
```

⏱ Puede tardar 5–15 min (descarga de torch y del modelo SBERT la primera vez).

---

## 4. Restaurar corpus y modelo (PASO CRÍTICO)

`data/` está **ignorada por git**. Un clon limpio **no tiene** la base vectorial ni
el modelo entrenado. Sin esto, `/health` dará `"modelo_rf": false` y las
evaluaciones fallarán.

```bash
cd /opt/verificador
sudo -u verificador curl -L -O https://github.com/mndf01/verificador-de-veracidad-enfoque-eclesial/releases/download/v1.0.0/artefactos-verificador.zip
sudo -u verificador tar -xf artefactos-verificador.zip
sudo -u verificador rm artefactos-verificador.zip
```

**Verificación (debe imprimir 2965):**

```bash
cd /opt/verificador
sudo -u verificador .venv/bin/python -c "
from src.base_datos.chromaDB import get_coleccion
c = get_coleccion(con_embedding=False, crear=False)
print('documentos:', c.count())
"
```

Y el modelo:

```bash
sudo -u verificador ls -lh /opt/verificador/data/modelo_rf.joblib
```

**Si la descarga falla** (sin acceso al release), el plan B es reconstruir
(más lento, ~1–2 h, requiere internet y escribe en `data/`):

```bash
cd /opt/verificador
sudo -u verificador .venv/bin/python -m src.cli setup      # ETL + indexado (2965 docs)
sudo -u verificador .venv/bin/python -m src.cli entrenar --dataset data/etiquetado.csv
```

> Si el plan B no tiene `data/etiquetado.csv`, primero:
> `sudo -u verificador .venv/bin/python -m src.cli dataset-generar --n 500`
> (descarga noticias reales; puede tardar horas). **Preferir siempre el release.**

---

## 5. Variables de entorno

```bash
cd /opt/verificador
sudo -u verificador cp .env.example .env
sudo -u verificador chmod 600 .env
```

Editar `/opt/verificador/.env`:

```ini
TYPESAFE_API_KEY=<pedir al responsable; si falta, dejar vacío>
VV_CORS_ORIGINS=*
VV_LOG_LEVEL=info
```

- Si **no** se dispone de `TYPESAFE_API_KEY`, dejar vacío: el sistema funciona solo
  con el modelo ML (JEV queda neutralizado). **No inventar una key.**
- `VV_CORS_ORIGINS` se acota después, cuando se conozca el dominio real.

**Verificación:** `sudo -u verificador test -s .env && echo "env ok"`.

---

## 6. Arranque de prueba (antes de dejarlo como servicio)

```bash
cd /opt/verificador
sudo -u verificador bash -c 'set -a && . ./.env && set +a && .venv/bin/uvicorn src.api.servidor:app --host 127.0.0.1 --port 8000' &
sleep 15
curl -s http://127.0.0.1:8000/health
```

**Verificación (salida esperada, valores exactos):**

```json
{"ok":true,"modelo_rf":true,"jev":false,"corpus_admin_fragmentos":0,"version":"1.0.0"}
```

- `jev` será `true` solo si hay `TYPESAFE_API_KEY`.
- Si `ok` es `false`, el paso 4 no se completó bien.

Probar el panel y una evaluación real:

```bash
curl -s -o /dev/null -w "panel: %{http_code}\n" http://127.0.0.1:8000/panel/

curl -s -X POST http://127.0.0.1:8000/evaluar \
  -H "Content-Type: application/json" \
  -d '{"premisa":"El bautismo es necesario para la salvación"}'
```

Debe devolver `"veredicto":"proximo"` y un bloque `"estrellas"`.

Detener el proceso de prueba antes de seguir:

```bash
pkill -f "uvicorn src.api.servidor" || true
```

---

## 7. Dejarlo como servicio (systemd)

```bash
cd /opt/verificador
sudo cp deploy/verificador.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now verificador
sleep 20
systemctl status verificador --no-pager
```

**Verificación:**

```bash
systemctl is-active verificador        # active
curl -s http://127.0.0.1:8000/health
```

Si el proyecto se clonó en otra ruta, editar `WorkingDirectory`, `EnvironmentFile`,
`ExecStart` y `ReadWritePaths` del unit antes de copiarlo.

---

## 8. Exponer el puerto (solo en Incus)

En el **host** (no dentro del contenedor):

```bash
incus config device add verificador web proxy \
    listen=tcp:0.0.0.0:8000 connect=tcp:127.0.0.1:8000
curl -s http://<IP_DEL_HOST>:8000/health
```

Producción con dominio → poner Caddy/nginx delante con HTTPS (ver `ADMIN.md` §3).

---

## 9. Playbook de errores

| Síntoma | Causa probable | Acción |
|---|---|---|
| `pip install` falla con `requires-python >=3.12` | Python 3.11 (Debian 12) | Recrear contenedor con `ubuntu/24.04` o `debian/13` |
| `No module named 'src'` / `verificador: not found` | Falta `pip install -e .` | `sudo -u verificador .venv/bin/pip install -e . --no-deps` |
| Descarga de **torch con CUDA** (~2 GB) | Se instaló torch antes de fijar el índice | `pip uninstall -y torch && pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `/health` → `"modelo_rf": false` | Falta `data/modelo_rf.joblib` | Repetir §4 (release) o `verificador entrenar` |
| Corpus `0` documentos | Falta `data/chroma/` | Repetir §4 o `verificador setup` |
| `CERTIFICATE_VERIFY_FAILED` al cargar el modelo | Proxy/antivirus interceptando TLS | Si el modelo ya está en caché, es inocuo; si no, configurar CA del proxy |
| `Address already in use` | Otro proceso en 8000 | `pkill -f "uvicorn src.api.servidor"` o cambiar puerto |
| `401 No autenticado` en `/admin/*` | Falta el token | Hacer login y usar `Authorization: Bearer <token>` |
| Panel devuelve 404 | Falta `src/api/static/` | Verificar que el clon esté completo (`git status`) |
| Servicio reinicia en bucle | `.env` inexistente o error de import | `journalctl -u verificador -n 80` |

---

## 10. Actualizar (después del despliegue)

```bash
cd /opt/verificador
sudo -u verificador bash deploy/actualizar.sh
```

Hace `git pull --ff-only`, reinstala dependencias **solo si cambió**
`requirements.lock.txt`, reinicia y verifica `/health` hasta 60 s. Si falla,
imprime el rollback exacto.

> **Nunca** actualizar dependencias “a mano” en producción sin pasar los tests:
> eso es lo que rompe el sistema. El lock existe para eso.

---

## 11. Reglas para el agente

- **No** instalar Docker ni nada que empaquete el proyecto: es Python puro.
- **No** usar `pip install -e .` sin el lock en el servidor (arrastra versiones nuevas).
- **No** commitear ni imprimir el contenido de `.env` (contiene la API key).
- **No** modificar `config.toml` en producción para “probar”: los pesos del IVR y
  los umbrales están fijados por la tesis. El único ajuste permitido es el toggle
  de JEV, y se hace desde el panel (`/panel/` → Configuración).
- **No** ejecutar el ETL (`verificador setup`) si el release ya restauró el corpus.
- Si algo no cuadra, **detenerse y reportar** en vez de improvisar rutas.

---

## 12. Reporte final esperado

Al terminar, informar:

```
Instalación: OK
Ruta: /opt/verificador
Revisión: <git rev-parse --short HEAD>
Python: <python3 --version>
Corpus base: 2965 documentos
Modelo RF: presente
JEV: activo | inactivo (sin API key)
Servicio: systemd `verificador` activo
Panel: http://<host>:8000/panel/  (crear el primer administrador)
Salud: {"ok":true,"modelo_rf":true,...}
Pendiente: acotar VV_CORS_ORIGINS y configurar HTTPS
```
