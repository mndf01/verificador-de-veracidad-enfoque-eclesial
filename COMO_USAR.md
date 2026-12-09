# Cómo usar el Verificador de Veracidad (referencia rápida)

Guía para ejecutar el programa desde la terminal. Todo parte de la raíz del
proyecto (`verificador-de-veracidad-enfoque-eclesial/`).

---

## 1. Activar el entorno virtual

El programa usa un entorno virtual (`venv`) con sus propias dependencias. Hay
dos formas de usarlo.

### Opción A — Activar el venv (recomendada para sesiones largas)

```bash
source .venv/bin/activate
```

> En Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`

Tras activarlo, el prompt suele mostrar `(.venv)` al principio. Desde ahí puedes
usar directamente `python`, `pytest` y el comando `verificador`.

### Opción B — Sin activar (atajo puntual)

Usas el Python del venv por su ruta, sin cambiar nada:

```bash
.venv/bin/python -m src.cli ...
```

> En Windows: `.\.venv\Scripts\python.exe -m src.cli ...`

Ambas formas son equivalentes. En los ejemplos de abajo se muestra primero el
comando activando el venv y, entre paréntesis, la forma "sin activar".

---

## 2. Compilar / instalar (solo la primera vez)

Si es la primera vez que clonas el repo:

```bash
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Y para restaurar la base de datos vectorial (ChromaDB) y el modelo entrenado,
descomprime los artefactos (o regenera con `verificador setup`).

---

## 3. Comandos disponibles

Listado general:

```bash
verificador --help
# (sin activar: .venv/bin/python -m src.cli --help)
```

| Comando | Qué hace |
|---|---|
| `verificador chat` | Sesión interactiva para probar el modelo. |
| `verificador evaluar URL` | Evalúa una noticia por URL hasta el veredicto. |
| `verificador setup` | ETL completo + indexa el corpus en Chroma. |
| `verificador dataset-generar` | Genera el CSV de entrenamiento del RF. |
| `verificador entrenar` | Entrena y guarda el Random Forest. |

---

## 4. Chat interactivo

```bash
verificador chat
# (sin activar: .venv/bin/python -m src.cli chat)
```

Con un PDF externo cargado en la sesión (expansión dinámica):

```bash
verificador chat --pdf tests/ejemplos/decreto_diocesano_ejemplo.pdf
```

### Qué escribir dentro del chat

| Entrada | Acción |
|---|---|
| `https://...` | Evalúa esa noticia (descarga el cuerpo y lo analiza). |
| `cualquier texto` | Lo evalúa como afirmación directa a contrastar. |
| `/pdf RUTA` | Carga un PDF externo de forma transitoria. |
| `/pdf off` | Descarga el PDF cargado y vuelve al corpus cerrado. |
| `/historial` | Muestra las noticias evaluadas en la sesión. |
| `/modelo` | Muestra hiperparámetros y clases del Random Forest. |
| `/ayuda` | Lista los comandos disponibles. |
| `/salir` | Termina la sesión (también `Ctrl+D`). |

---

## 5. Evaluar una noticia (URL) sin entrar al chat

```bash
verificador evaluar "https://www.vaticannews.va/es/papa/news/..."
```

Opciones útiles:

```bash
# Sin preguntas: usa la premisa dada o el titular tal cual
verificador evaluar "URL" --no-interactivo

# Con una premisa explícita
verificador evaluar "URL" --premisa "El bautismo es necesario"

# Con PDF externo (expansión dinámica) y más evidencias
verificador evaluar "URL" --pdf ruta/al/decreto.pdf --n-resultados 10
```

---

## 6. Preparar el corpus (ETL + indexado)

```bash
verificador setup
```

Para solo ejecutar el ETL sin reindexar:

```bash
verificador setup --no-indexar
```

---

## 7. Generar el dataset y entrenar el modelo

```bash
# Diagnóstico rápido sobre una muestra (sin escribir CSV)
verificador dataset-generar --n 30 --solo-diagnostico

# Generar el CSV etiquetado
verificador dataset-generar --n 500 --salida data/etiquetado.csv

# Entrenar y guardar el Random Forest
verificador entrenar --dataset data/etiquetado.csv --salida data/modelo_rf.joblib
```

---

## 8. Probar piezas sueltas (módulos individuales)

```bash
# IVR directo sobre una premisa
.venv/bin/python -m src.vectorizacion.ivr "El bautismo esta prohibido"

# IVR combinando un PDF externo
.venv/bin/python -m src.vectorizacion.ivr "El parroco acompanara a los novios" --pdf tests/ejemplos/decreto_diocesano_ejemplo.pdf

# Extraer el texto de una noticia (sin evaluar)
.venv/bin/python -m src.web_extractor "https://..."

# Solo el titular
.venv/bin/python -m src.web_extractor "https://..." --titulo

# Validar el tesauro ontológico
.venv/bin/python -m src.procesamiento_nlp.tesauro_tools validar

# Predecir veredicto desde consola (requiere modelo entrenado)
.venv/bin/python -m src.modelo.rf --predecir "El bautismo esta prohibido"
```

---

## 9. Correr los tests

```bash
pytest -v                       # suite completa
pytest tests/test_orquestador.py -v
pytest tests/test_ivr.py -k "TestAuditoriaRegresion" -v
pytest tests/test_expansion_dinamica.py -v
```

> Sin activar el venv: `.venv/bin/python -m pytest -v`

---

## 10. Notas rápidas

- **Usa URLs** (modo oficial) para resultados fiables; el texto libre corto puede
  quedar fuera de la distribución del modelo.
- La primera ejecución descarga el modelo SBERT (~470 MB).
- `data/` no se commitea: se regenera con `verificador setup`.
