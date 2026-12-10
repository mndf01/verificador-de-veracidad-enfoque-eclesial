# Despliegue y Panel de Administración

Guía para poner en producción el verificador (API + panel admin) en un servidor.

---

## 1. Arquitectura

```
                    ┌──────────────────────────────────────────────┐
   Panel web  ──────┤  /panel        (HTML+JS, login con token)     │
   Extensión  ──────┤  /evaluar      (público: veredicto RF + JEV)  │
   Chrome           │  /auth/*       (registro, login, logout)      │
                    │  /admin/*      (documentos, config, telemetría)│
                    └───────────────────┬──────────────────────────┘
                                        │
                 ┌──────────────────────┼───────────────────────┐
                 │ SQLite (panel)       │ ChromaDB              │
                 │ data/admin/admin.db  │ corpus_canonico (base)│
                 │ data/admin/pdf/      │ corpus_admin (nuevo)  │
                 └──────────────────────┴───────────────────────┘
```

**Regla clave:** el corpus base (`corpus_canonico`, de la tesis) es de **solo
lectura**. Todo lo que cargan los administradores va a `corpus_admin`, una
colección separada que se puede editar y eliminar sin tocar la base.

---

## 2. Despliegue en contenedor Incus

> Para un agente o instalación paso a paso, usar el runbook
> **[INSTALACION_AGENTE.md](INSTALACION_AGENTE.md)**: incluye preflight, el paso
> crítico de restaurar el corpus y el playbook de errores.

El proyecto es Python puro: **no necesita Docker**. En Incus se crea un contenedor
y se clona el repositorio dentro.

```bash
# En el host Incus
incus launch images:ubuntu/24.04 verificador   # Python 3.12 (Debian 12 trae 3.11)
incus exec verificador -- bash

# Dentro del contenedor
apt update && apt install -y python3 python3-venv python3-pip git curl
adduser --system --group --home /opt/verificador verificador
su -s /bin/bash verificador

git clone <URL_DEL_REPO> /opt/verificador
cd /opt/verificador
bash deploy/instalar.sh
```

> `deploy/instalar.sh` crea el venv, instala torch CPU y las versiones **exactas**
de `requirements.lock.txt` (las que pasan la suite de pruebas).

### Publicar el puerto

```bash
# En el host: reenviar un puerto del host al contenedor
incus config device add verificador web proxy \
    listen=tcp:0.0.0.0:8000 connect=tcp:127.0.0.1:8000
```

### Arranque automático dentro del contenedor

Instalar el unit de systemd incluido (ver sección 3) dentro del contenedor; Incus
lo respeta al iniciar el contenedor.

---

## 3. Despliegue directo en el servidor (systemd)

El camino más simple y el que menos piezas mueve: clonar el repo y dejarlo como
servicio del sistema.

```bash
# 1. Clonar como el usuario del servicio
sudo adduser --system --group --home /opt/verificador verificador
sudo -u verificador git clone <URL_DEL_REPO> /opt/verificador
cd /opt/verificador

# 2. Instalar (venv + torch CPU + lock)
sudo -u verificador bash deploy/instalar.sh

# 3. Configurar variables de entorno
sudo -u verificador cp .env.example .env
sudo -u verificador nano .env      # TYPESAFE_API_KEY y VV_CORS_ORIGINS

# 4. Servicio systemd
sudo cp deploy/verificador.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now verificador
systemctl status verificador
curl http://127.0.0.1:8000/health
```

El unit ya trae `EnvironmentFile`, `RestartSec`, usuario sin privilegios,
`ReadWritePaths=/opt/verificador/data` y `MemoryMax=3G`. Ajustar `WorkingDirectory`
y `User` si se clona en otra ruta.

> **workers = 1**: ChromaDB persistente y el modelo en memoria no admiten varias
> instancias escribiendo a la vez. Para escalar, usar una réplica con su propio
> volumen `data/` detrás de un balanceador.

### HTTPS

Poner Caddy (o nginx) delante para TLS automático:

```
verificador.diocesis.org {
    reverse_proxy 127.0.0.1:8000
}
```

En `.env`, acotar `VV_CORS_ORIGINS` al dominio del panel y al ID de la extensión.

---

## 3-bis. Actualizar sin romper nada

El riesgo real de una actualización no es el empaquetado, son **las
actualizaciones de dependencias**. Por eso:

- `pyproject.toml` declara rangos (`>=`), pero el servidor instala
  **`requirements.lock.txt`** con versiones exactas.
- `deploy/actualizar.sh` solo reinstala dependencias si el lock cambió, y si el
  servicio no queda sano muestra cómo volver a la revisión anterior.

```bash
cd /opt/verificador
sudo -u verificador bash deploy/actualizar.sh
```

Qué hace, en orden: `git pull --ff-only` → reinstala el lock solo si cambió →
re-registra el paquete editable → reinicia el servicio → espera `/health` hasta
60 s → si falla, imprime los pasos de rollback.

Para actualizar dependencias a propósito (y probarlas antes):

```bash
# en una rama, no en producción
pip install --upgrade <paquete>
pytest -q                       # deben pasar los 254 tests
pip freeze | grep -viE "^(torch|triton|nvidia|verificador)" > requirements.lock.txt
git commit -am "chore(deps): actualiza <paquete>"
```

---

## 4. Primer acceso al panel

1. Abrir `https://<dominio>/panel/`.
2. Enlace **"crea el primer administrador"** → se crea sin token (bootstrap).
3. A partir de ahí, **todo usuario nuevo requiere estar logueado** como admin.

Todos los usuarios son administradores (no hay roles) y cada uno tiene su cuenta.

Requisitos de contraseña: mínimo 10 caracteres. Se guardan con **scrypt** + salt
(nunca en texto plano). Las sesiones son tokens opacos en SQLite con caducidad
de 12 h y se revocan al cerrar sesión.

---

## 5. Cargar documentos al corpus administrado

Tres formas, todas desde el panel (pestaña **Documentos**):

| Modo | Qué hace |
|---|---|
| **Subir PDF** | PDF **con texto seleccionable** (no OCR). Se segmenta por artículos/cánones/numerales o ventanas. |
| **Una página (URL)** | Descarga la página, extrae el texto y lo segmenta. Si la URL sirve un PDF, lo trata como PDF. |
| **Índice con enlaces (crawl)** | Recorre enlaces del **mismo dominio** (profundidad 1, máximo 20 páginas) e ingiere cada una. Para índices tipo *vatican.va*. |

El administrador **asigna el nivel de autoridad** (0.33, 0.55, 0.66, 0.70, 0.85,
1.00) y una categoría opcional. Ese nivel entra en el IVR como señal `J`.

Puede **eliminar** cualquier documento cargado: se borra del índice, del registro
y el archivo PDF del disco.

> Sin OCR: un PDF escaneado (solo imágenes) se rechaza con un mensaje claro.

---

## 6. Configuración en caliente

Desde la pestaña **Configuración** se puede **encender/apagar JEV** sin reiniciar.
Se guarda en SQLite (`config_runtime`) y tiene prioridad sobre `config.toml`.

Los pesos del IVR y los umbrales **no** se exponen: están fijados en
`config.toml` para preservar la reproducibilidad de la tesis.

---

## 7. Telemetría (para usuarios no técnicos)

La pestaña **Resumen** muestra:

- evaluaciones totales y del período,
- tasa de error y duración media,
- distribución de veredictos,
- evaluaciones por día (gráfico de barras),
- documentos y fragmentos cargados,
- últimas evaluaciones.

Cada llamada a `/evaluar` registra: veredicto, confianza, fuente (URL/premisa),
si JEV estaba activo y la duración.

---

## 8. Endpoints

| Método | Ruta | Auth | Descripción |
|---|---|---|---|
| GET | `/health` | — | estado (modelo, JEV, fragmentos admin) |
| POST | `/evaluar` | — | `{url}` o `{premisa}` → veredicto + estrellas |
| POST | `/auth/register` | opcional | alta (el primero es libre) |
| POST | `/auth/login` | — | `{usuario, password}` → token |
| POST | `/auth/logout` | Bearer | cierra sesión |
| GET | `/auth/me` | Bearer | usuario de la sesión |
| GET | `/admin/documentos` | Bearer | lista documentos admin |
| POST | `/admin/documentos/pdf` | Bearer | sube PDF (multipart) |
| POST | `/admin/documentos/url` | Bearer | agrega URL o crawl |
| DELETE | `/admin/documentos/{id}` | Bearer | elimina documento |
| GET/POST | `/admin/config` | Bearer | toggle JEV |
| GET | `/admin/telemetria` | Bearer | estadísticas + últimas |
| GET | `/admin/usuarios` | Bearer | lista administradores |

Documentación interactiva de la API: `https://<dominio>/docs`.

---

## 9. Respuesta de `/evaluar` (lectura gráfica)

Además del veredicto, la API devuelve el bloque visual que usan la extensión y el CLI:

```json
{
  "veredicto": "proximo",
  "probabilidad": 0.91,
  "estrellas": 5,
  "estrellas_max": 5,
  "estrellas_texto": "★★★★★",
  "etiqueta_respaldo": "Respaldo alto en el corpus"
}
```

Las estrellas miden **respaldo en el corpus**, no verdad absoluta:

| Clase | Estrellas |
|---|---|
| `proximo` | 4 (o 5 si confianza ≥ 0.80) |
| `distante` | 2 (o 3 si confianza ≥ 0.65) |
| `no_definido` | 1 |

La regla vive en `src/presentacion.py` (única fuente de verdad).

---

## 10. Copias de seguridad

Todo el estado está en `data/` (sin base de datos externa que respaldar):

```bash
# En el servidor o dentro del contenedor Incus
cd /opt/verificador
tar czf /var/backups/verificador-$(date +%F).tar.gz data/
```

Incluye `data/admin/admin.db` (usuarios, documentos, telemetría), `data/chroma/`
(ambos corpus) y `data/admin/pdf/` (PDFs cargados).

Restaurar:

```bash
sudo systemctl stop verificador
cd /opt/verificador && tar xzf /var/backups/verificador-2026-01-01.tar.gz
sudo systemctl start verificador
```

---

## 11. Antes de salir a producción

- [ ] Rotar la `TYPESAFE_API_KEY` (nunca en el repo).
- [ ] Acotar `VV_CORS_ORIGINS` al dominio real y al ID de la extensión.
- [ ] Servir por **HTTPS**.
- [ ] Contraseñas de al menos 10 caracteres; guardar el primer acceso en un gestor.
- [ ] Programar la copia de seguridad de `data/` (cron diario).
- [ ] Verificar `/health` con el monitor del servidor.
- [ ] Actualizar solo con `deploy/actualizar.sh` (versiones fijadas en el lock).
