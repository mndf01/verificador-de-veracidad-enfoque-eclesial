# Extensión de Chrome — Verificador de Veracidad

Extensión (Manifest V3) que contrasta la noticia de la pestaña activa —o una
afirmación escrita— contra el corpus doctrinal de la Iglesia Católica, usando el
**ensamble Random Forest + JEV**.

## Estructura

```
extension/
├── manifest.json        # Manifest V3 (permisos, iconos, action, options_page)
├── popup.html/css/js    # ventana de la extensión: verificar + veredicto con estrellas
├── resaltado.js/css     # resaltado y citas sobre la propia noticia
├── options.html/js      # configuración: URL del servidor + probar conexión
├── icons/               # 16, 32, 48 y 128 px
├── empaquetar.sh        # genera dist/verificador-extension-v<version>.zip
└── README.md
```

## Requisitos

1. **Servidor del verificador corriendo** (la extensión no ejecuta Python).
   Ver `INSTALACION_AGENTE.md` / `ADMIN.md`.
2. **URL del servidor** configurada en la extensión (ver abajo).

## Instalación (modo desarrollador)

1. Abre `chrome://extensions`.
2. Activa **Modo de desarrollador** (arriba a la derecha).
3. **Cargar descomprimida** → selecciona la carpeta `extension/`.
4. Clic en el icono de la extensión → **⚙ Configurar servidor**.

## Configurar el servidor

En la pantalla de configuración:

| Campo | Ejemplo |
|---|---|
| URL del servidor | `https://verificador.diocesis.org` |
| Prueba local | `http://127.0.0.1:8000` |

Pulsa **Probar conexión**: consulta `/health` y confirma que el modelo está listo.
La URL se guarda en `chrome.storage.local` (no viaja en el código).

> El manifiesto declara `host_permissions` para `http://*/*` y `https://*/*` para
> que funcione con cualquier dominio sin recompilar. Para una publicación pública
> en la Chrome Web Store conviene acotarlo al dominio real.

## Uso

- Abre una noticia y pulsa **Verificar esta página**, o
- escribe una afirmación y pulsa **Verificar afirmación**.

El popup muestra: veredicto con color, **estrellas de respaldo en el corpus**
(1–5), confianza, lectura de JEV (pertenencia al corpus) y las evidencias.

En textos de más de 175 palabras muestra además **las partes que coinciden con el
corpus** (IVR ≥ 0.55): cada una con su propio veredicto, su texto y las normas más
parecidas. Ese veredicto es solo del Random Forest; JEV arbitra únicamente el global.

Con **Verificar esta página**, esas partes se **resaltan también en la noticia**: al
pasar el cursor aparecen las citas del corpus, **Siguiente** las recorre y **Quitar**
las borra. El HTML del sitio no se modifica (CSS Custom Highlight API). No funciona en
el visor de PDF ni en páginas internas del navegador.

> Las estrellas miden **respaldo en el corpus**, no verdad absoluta. La regla vive
> en `src/presentacion.py` y la API la envía ya calculada.

## Empaquetar para distribuir

```bash
bash extension/empaquetar.sh
# → dist/verificador-extension-v1.0.0.zip
```

El zip tiene `manifest.json` en la raíz, como exige Chrome. Sirve para entrega
manual o para subir a la Chrome Web Store (requiere cuenta de desarrollador).

## Sin JEV

Si el servidor no tiene `TYPESAFE_API_KEY`, el veredicto se calcula solo con el
modelo de Machine Learning y el popup lo indica (“JEV no disponible”).
