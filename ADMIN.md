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

## 2. Despliegue con Docker (recomendado)

Es el método más portable: un `Dockerfile` y un `docker-compose.yml`, sin
instalar Python ni dependencias en el servidor.

```bash
# 1. Copiar el proyecto al servidor (git clone o scp)
# 2. Configurar variables
cp .env.example .env
nano .env            # poner TYPESAFE_API_KEY y VV_CORS_ORIGINS

# 3. Levantar
docker compose up -d --build

# 4. Ver estado
docker compose logs -f
curl http://localhost:8000/health
```

Los datos (ChromaDB, SQLite, PDFs y caché del modelo) quedan en el volumen
`datos`, así que `docker compose down` no los borra.

### HTTPS

Poner Caddy (o nginx) delante para TLS automático:

```
verificador.diocesis.org {
    reverse_proxy 127.0.0.1:8000
}
```

En `.env`, acotar `VV_CORS_ORIGINS` al dominio del panel y al ID de la extensión.

---

## 3. Despliegue sin Docker (alternativa)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
export TYPESAFE_API_KEY="..."
uvicorn src.api.servidor:app --host 0.0.0.0 --port 8000 --workers 1
```

> **workers = 1**: ChromaDB persistente y el modelo en memoria no están pensados
> para varios workers escribiendo a la vez. Para escalar, usar una réplica con
> volumen propio detrás de un balanceador.

Con systemd, un unit mínimo:

```ini
[Service]
WorkingDirectory=/opt/verificador
EnvironmentFile=/opt/verificador/.env
ExecStart=/opt/verificador/.venv/bin/uvicorn src.api.servidor:app --host 0.0.0.0 --port 8000
Restart=always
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

Todo el estado está en `data/`:

```bash
docker run --rm -v verificador_datos:/datos -v "$PWD":/backup alpine \
  tar czf /backup/backup-$(date +%F).tar.gz -C /datos .
```

Incluye `admin/admin.db` (usuarios, docs, telemetría), `chroma/` (ambos corpus) y
`admin/pdf/`.

---

## 11. Antes de salir a producción

- [ ] Rotar la `TYPESAFE_API_KEY` (nunca en el repo).
- [ ] Acotar `VV_CORS_ORIGINS` al dominio real y al ID de la extensión.
- [ ] Servir por **HTTPS**.
- [ ] Contraseñas de al menos 10 caracteres; guardar el primer acceso en un gestor.
- [ ] Programar la copia de seguridad de `data/`.
- [ ] Verificar `/health` con el monitor del servidor.
