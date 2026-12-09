# Demostración Funcional del Prototipo y Respaldo de Casos Extraídos (Anti-*Link Rot*)

Este directorio concentra la **validación funcional de extremo a extremo** de la Capa V del prototipo (`verificador chat` y `verificador evaluar`), junto con el **archivo documental permanente** de los textos extraídos de cada noticia evaluada (correspondiente a la subsección **4.4.3** y al **Anexo IV** del libro de tesis, versión 9.0).

---

## ¿Por qué se archivan los textos extraídos de las URLs?

Las direcciones web de medios digitales están expuestas a **obsolescencia de enlaces (*link rot*)**, reediciones silenciosas o incorporación posterior de muros de pago (*paywalls*). Para garantizar la **replicabilidad científica y auditabilidad permanente** de la demostración incluso si alguna URL desaparece en el futuro:

1. Cada noticia web fue evaluada **en vivo** contra la URL original mediante `trafilatura` y `src/orquestador.py` el **9 de diciembre de 2026**.
2. El texto íntegro extraído se preservó en formato UTF-8 en [`textos_archivados/`](textos_archivados/) junto con su URL original, titular, fecha/hora de captura, conteo de palabras, número de ventanas (175 palabras / solape 50) y **huella criptográfica SHA-256**.
3. El archivo estructurado [`manifesto_casos_demo.json`](textos_archivados/manifesto_casos_demo.json) almacena además el informe completo del IVR (`SB`, `L`, `SO`, `J`), los conceptos del tesauro activados, las cinco evidencias recuperadas y la distribución de probabilidades del Random Forest.

> **Garantía fuera de muestra:** Las tres noticias web seleccionadas (Casos 1, 2 y 3) fueron publicadas en diciembre de 2026 y son **completamente ajenas** a las 1.555 noticias empleadas en el conjunto de datos de entrenamiento y evaluación (`data/etiquetado.csv`).

---

## Resumen de los 4 casos funcionales

| Caso | Medio / Fuente | Modalidad | Extensión | Veredicto (Confianza) | Distribución RF (`P / D / ND`) | `IVR` máx. / med. / mín. | Conceptos tesauro | Cita normativa determinante | Respaldo textual |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Caso 1** | *Vatican News* (episcopado y *Christus Dominus*) | `chat` + `evaluar` | 609 pal. (5 vent.) | **`próximo` (96 %)** | `96 % / 4 % / 0 %` | `0,663 / 0,609 / 0,545` | 10 | `CIC, canon 342` (Nivel 3, $J=1,00$) | [`caso1_vaticannews_episcopado.txt`](textos_archivados/caso1_vaticannews_episcopado.txt) |
| **Caso 2** | *Vatican News* (expectación por viaje papal) | `chat` | 464 pal. (4 vent.) | **`distante` (74 %)** | `21 % / 74 % / 5 %` | `0,508 / 0,442 / 0,325` | 6 | `CIC, canon 399` (Nivel 3, $J=1,00$) | [`caso2_vaticannews_viaje_croacia.txt`](textos_archivados/caso2_vaticannews_viaje_croacia.txt) |
| **Caso 3** | *Xataka* (reseña de smartphone con altavoz Bose) | `chat` | 338 pal. (3 vent.) | **`no_definido` (97 %)** | `0 % / 3 % / 97 %` | `0,323 / 0,243 / 0,219` | **0 (ninguno)** | `CIC, canon 894` (fuera de dominio) | [`caso3_xataka_movil_bose.txt`](textos_archivados/caso3_xataka_movil_bose.txt) |
| **Caso 4** | Nota diocesana + `/pdf` (`decreto_diocesano_ejemplo.pdf`) | `chat --pdf` | 96 pal. (1 vent.) + 9 frag. PDF | **`próximo` (85 %)** | `85 % / 14 % / 1 %` | `0,585 / 0,474 / 0,352` | 2 | `CIC, canon 1706` (`corpus`) + Art. 1, 2, 5 (`PDF`, $J=0,33$) | [`caso4_nota_diocesana_matrimonio.txt`](textos_archivados/caso4_nota_diocesana_matrimonio.txt) |

---

## Capturas de ejecución y análisis técnico

### Caso 1 — Noticia doctrinal con respaldo canónico directo (`próximo`, 96 %)
* **URL original:** `https://www.vaticannews.va/es/papa/news/2026-12/papa-leon-el-episcopado-debe-estar-abierto-con-solicitud.html`
* **SHA-256 (UTF-8):** `4c13c25fff3695d675bf492afc70609b68dd10ed4ae4022e5ddef3d52061fefc`
* **Hallazgo clave:** Ante la catequesis sobre el ministerio episcopal y el Decreto *Christus Dominus*, el prototipo recupera de forma autónoma `CIC, canon 342` (`SB=0,803`, `L=0,035`, `SO=0,917`, `J=1,000`, `IVR=0,663`) sobre el Sínodo de los Obispos junto con los numerales 5 y 36 del propio Decreto *Christus Dominus* (`J=0,700`). A igualdad de cobertura ontológica (`SO=0,917`), la jerarquía canónica $J$ ubica el canon universal en primer lugar.

![Figura 14: Caso 1 en verificador chat](figuras/Figura_14_Caso1_Proximo_Chat.png)

![Figura 15: Auditoría de señales IVR del Caso 1 en verificador evaluar](figuras/Figura_15_Caso1_Proximo_Evaluar_Senales.png)

### Caso 2 — Crónica eclesial sin respaldo normativo directo (`distante`, 74 %)
* **URL original:** `https://www.vaticannews.va/es/iglesia/news/2026-12/papa-leon-viaje-croacia-eslovenia-alegria-iglesia.html`
* **SHA-256 (UTF-8):** `48873998e6f0e36d9e7cf06484ac20a362e75bf60398bf89d41c57000055df6a`
* **Hallazgo clave:** Proviene del **mismo medio oficial (`vaticannews.va`)** que el Caso 1, pero relata expectativas comunitarias por un viaje pastoral sin contenido normativo cubierto por el corpus. Confirma en operación real la ausencia de memorización de dominios y la semántica estricta de `distante` (*"el corpus no respalda esta noticia"*, sin afirmar falsedad).

![Figura 16: Caso 2 en verificador chat](figuras/Figura_16_Caso2_Distante_Chat.png)

### Caso 3 — Noticia secular fuera de dominio (`no_definido`, 97 %)
* **URL original:** `https://www.xataka.com/seleccion/su-procesador-su-pantalla-mejor-este-movil-su-precio-como-su-altavoz-bose-para-escuchar-musica`
* **SHA-256 (UTF-8):** `ff301c337a664a4697bc8a75cab26f37ade69bf3edb0630732b3e2e0c46609be`
* **Hallazgo clave:** Cero conceptos del tesauro activados (`Conceptos del tesauro: ninguno`), validando en vivo la Fase 2 de poda empírica anti-polisemia (112 conceptos, 843 formas) y la renormalización dinámica del denominador del IVR cuando `SO = n/a`.

![Figura 17: Caso 3 en verificador chat](figuras/Figura_17_Caso3_NoDefinido_Chat.png)

### Caso 4 — Expansión Dinámica con normativa particular en PDF efímero (`/pdf`, 85 %)
* **Documento PDF cargado en sesión:** [`tests/ejemplos/decreto_diocesano_ejemplo.pdf`](../../tests/ejemplos/decreto_diocesano_ejemplo.pdf) (*Decreto Diocesano N.º 12/2024*, 3 páginas, 9 fragmentos segmentados automáticamente con `Nivel 1 · normativa externa`, $J=0,33$).
* **SHA-256 del comunicado evaluado:** `891b7ba2800b22aa1b9da01e2bdf3f26bf834dc59998e68a587a9e0410b6b9ae`
* **Hallazgo clave:** Combina en el mismo ranking `CIC, canon 1706` (`Origen: corpus`, Nivel 3, $J=1,00$) con los Artículos 1, Preámbulo, 5 y 2 del decreto diocesano (`Origen: PDF`, Nivel 1, $J=0,33$). Aunque el Preámbulo del PDF obtiene mayor similitud semántica (`SB=0,795`) que el canon del CIC (`SB=0,742`), la escala jerárquica $J$ conserva la precedencia del derecho universal sin ocultar la norma diocesana específica. Al cerrar la sesión, el índice efímero se destruye sin alterar ChromaDB.

![Figura 18: Caso 4 con expansión dinámica en PDF](figuras/Figura_18_Caso4_Expansion_PDF_Chat.png)

---

## Cómo reproducir los casos (en vivo y en modo *offline* archivado)

### Reproducción en vivo (requiere acceso a las URLs originales)

```bash
# Modo conversacional enriquecido (pegar las URLs o cargar el PDF con /pdf)
verificador chat

# Auditoría detallada de señales (SB, L, SO, J) sobre el Caso 1
verificador evaluar --no-interactivo "https://www.vaticannews.va/es/papa/news/2026-12/papa-leon-el-episcopado-debe-estar-abierto-con-solicitud.html"

# Sesión interactiva con el Decreto Diocesano precargado (Caso 4)
verificador chat --pdf tests/ejemplos/decreto_diocesano_ejemplo.pdf
```

### Reproducción *offline* desde los textos archivados (si una URL deja de existir)

El siguiente fragmento re-evalúa exactamente el texto preservado en [`manifesto_casos_demo.json`](textos_archivados/manifesto_casos_demo.json) sin requerir conexión a internet, comprobando además su integridad SHA-256:

```python
import hashlib, json
from pathlib import Path
from src.orquestador import evaluar_noticia

manifesto = json.loads(
    Path("docs/demo_prototipo/textos_archivados/manifesto_casos_demo.json").read_text(encoding="utf-8")
)

for caso in manifesto["casos"]:
    texto = caso["texto_extraido"]
    assert hashlib.sha256(texto.encode("utf-8")).hexdigest() == caso["sha256"]
    ruta_pdf = Path("tests/ejemplos/decreto_diocesano_ejemplo.pdf") if caso["id"] == "caso4" else None
    res = evaluar_noticia(
        url=caso["url"],
        extraer_contenido=lambda _u, t=texto: t,
        extraer_titular=lambda _u, ti=caso["titular"]: ti,
        ruta_pdf=ruta_pdf,
    )
    print(f"{caso['id']}: {res.veredicto} ({res.probabilidad:.1%}) | IVR={res.informe_ivr['ivr_max']:.3f}")
```
