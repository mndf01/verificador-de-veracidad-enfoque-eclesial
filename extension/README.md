# Extensión de Chrome — Verificador de Veracidad

Extensión (Manifest V3) que contrasta la noticia de la pestaña activa —o una
afirmación escrita— contra el corpus doctrinal de la Iglesia Católica, usando el
**ensamble Random Forest + JEV**.

## Requisitos

1. **Servidor local corriendo** (el motor Python no corre dentro de Chrome):
   ```bash
   # desde la raíz del proyecto, con el venv activado y la API key de JEV:
   export TYPESAFE_API_KEY="tu_key"
   .venv/bin/uvicorn src.api.servidor:app --host 127.0.0.1 --port 8000
   ```
2. Modelo Random Forest entrenado (`data/modelo_rf.joblib`).

## Instalación de la extensión

1. Abre Chrome y ve a `chrome://extensions`.
2. Activa el **Modo de desarrollador** (arriba a la derecha).
3. Pulsa **"Cargar descomprimida"** y selecciona la carpeta `extension/`.

## Uso

- Abre una noticia en una pestaña y pulsa **"Verificar esta página"**, o
- Escribe una afirmación doctrinal y pulsa **"Verificar afirmación"**.

El popup muestra el veredicto combinado (RF + JEV), la confianza, la lectura de
JEV (pertenencia al corpus) y las evidencias recuperadas.

## Notas

- El servidor usa CORS abierto (origen `*`) para que la extensión lo alcance.
  En producción hay que acotar `allow_origins` en `src/api/servidor.py`.
- Sin `TYPESAFE_API_KEY`, el veredicto se calcula solo con el Random Forest
  (JEV se neutraliza), igual que en el CLI.
