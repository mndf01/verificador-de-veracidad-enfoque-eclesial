// Resaltado sobre la propia noticia (lo inyecta popup.js en la pestaña).
//
// Localiza en la página los fragmentos que coinciden con el corpus, los pinta con
// la CSS Custom Highlight API (no modifica el HTML del sitio) y muestra las citas
// al pasar el cursor. Los estilos del resaltado están en resaltado.css.

(() => {
  // Al reinyectarse se retira el resaltado anterior.
  window.vvResaltado?.quitar();

  const OMITIR = "script,style,noscript,template,textarea,select,button,svg,iframe,[hidden],[aria-hidden='true']";
  const N_GRAMA = 4;            // palabras seguidas que deben coincidir para anclar
  const MIN_COINCIDENCIA = 0.4; // parte del fragmento que debe hallarse en la página
  const HUECO_MAX = 6;          // palabras sueltas sin anclar que se rellenan

  const ETIQUETA = { proximo: "Próximo al corpus", distante: "Distante del corpus",
                     no_definido: "Tema no cubierto" };

  const ESTILO = `
    :host { all: initial; }
    * { box-sizing: border-box; }
    .ventana, .barra {
      position: fixed; z-index: 2147483647; background: #fff; color: #1f2937;
      font: 13px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      border: 1px solid #d6d3d1; border-radius: 10px; box-shadow: 0 8px 28px rgba(0,0,0,.22);
    }
    .ventana { width: min(380px, calc(100vw - 20px)); overflow-y: auto; overscroll-behavior: contain; }
    [hidden] { display: none !important; }
    .cabecera {
      display: flex; justify-content: space-between; gap: 8px; align-items: center;
      padding: 8px 12px; border-bottom: 1px solid #e7e5e4; font-weight: 600;
    }
    .veredicto { padding: 1px 8px; border-radius: 999px; font-size: 11px; background: #f3f4f6; }
    .veredicto.proximo { background: #e8f5e9; color: #2e7d32; }
    .veredicto.distante { background: #fff8e1; color: #92580a; }
    .veredicto.no_definido { background: #e3f2fd; color: #1565c0; }
    .cuerpo { padding: 10px 12px; }
    .rotulo { margin: 0 0 6px; font-size: 11px; color: #6b7280; }
    .cita { font-weight: 600; color: #7a2335; }
    blockquote { margin: 3px 0; padding-left: 9px; border-left: 2px solid #c9a35b; overflow-wrap: anywhere; }
    .evidencia + .evidencia { margin-top: 12px; }
    a { color: #1e5aa8; font-size: 12px; }
    .barra { right: 16px; bottom: 16px; display: flex; gap: 6px; align-items: center; padding: 8px 10px; }
    button {
      font: inherit; font-size: 12px; padding: 4px 9px; cursor: pointer;
      border: 1px solid #d6d3d1; border-radius: 6px; background: #f8fafc; color: inherit;
    }
    button:hover { background: #e5e7eb; }
    :focus-visible { outline: 2px solid #1e5aa8; outline-offset: 1px; }`;

  // ---- Texto de la página ------------------------------------------------------

  // Palabras sin mayúsculas ni tildes, con su posición: así no estorban las
  // diferencias de comillas, guiones o espacios entre la página y el texto extraído.
  function palabrasDe(texto) {
    return [...texto.matchAll(/[\p{L}\p{M}\p{N}]+/gu)].map((m) => ({
      clave: m[0].normalize("NFD").replace(/\p{M}/gu, "").toLowerCase(),
      inicio: m.index, fin: m.index + m[0].length,
    }));
  }

  function bloqueDe(elemento, cache) {
    const camino = [];
    let bloque = elemento;
    while (bloque && !cache.has(bloque)) {
      camino.push(bloque);
      if (bloque === document.body || !/^(inline|contents)/.test(getComputedStyle(bloque).display)) break;
      bloque = bloque.parentElement;
    }
    const resultado = cache.get(bloque) || bloque;
    camino.forEach((el) => cache.set(el, resultado));
    return resultado;
  }

  // Une los nodos de texto visibles. Una palabra puede estar repartida entre varios
  // nodos ("<b>Ig</b>lesia"), pero nunca entre dos bloques.
  function leerPagina() {
    const recorrido = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    const nodos = [];
    const bloques = new Map();
    let texto = "";
    let anterior = null;
    for (let nodo = recorrido.nextNode(); nodo; nodo = recorrido.nextNode()) {
      const padre = nodo.parentElement;
      if (!padre || !nodo.data || padre.closest(OMITIR) || !padre.checkVisibility()) continue;
      const bloque = bloqueDe(padre, bloques);
      if (anterior && (bloque !== anterior.bloque || haySalto(anterior.nodo, nodo))) texto += "\n";
      anterior = { nodo, bloque, inicio: texto.length, fin: texto.length + nodo.data.length };
      nodos.push(anterior);
      texto += nodo.data;
    }
    const palabras = palabrasDe(texto);
    let k = 0;
    for (const p of palabras) {
      while (nodos[k].fin <= p.inicio) k++;
      p.nodo = k;
      p.bloque = nodos[k].bloque;
    }
    return { nodos, palabras };
  }

  function haySalto(a, b) {
    const hermano = a.nextSibling;
    return hermano?.nodeName === "BR" && Boolean(hermano.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
  }

  // ---- Localización de los fragmentos ------------------------------------------

  function indiceNgramas(palabras) {
    const indice = new Map();
    for (let i = 0; i + N_GRAMA <= palabras.length; i++) {
      const clave = palabras.slice(i, i + N_GRAMA).map((p) => p.clave).join(" ");
      if (indice.has(clave)) indice.get(clave).push(i);
      else indice.set(clave, [i]);
    }
    return indice;
  }

  // Mayor cadena de anclas que avanza a la vez en el fragmento y en la página: deja
  // fuera las frases repetidas en otro sitio (entradilla, etiquetas, pies de foto).
  function enOrden(anclas) {
    const colas = [];
    const previa = new Map();
    // A igual posición, de mayor a menor i, para no encadenar dos veces la misma.
    for (const ancla of [...anclas].sort((a, b) => a.pos - b.pos || b.i - a.i)) {
      let bajo = 0;
      let alto = colas.length;
      while (bajo < alto) {
        const medio = (bajo + alto) >> 1;
        if (colas[medio].i < ancla.i) bajo = medio + 1;
        else alto = medio;
      }
      previa.set(ancla, colas[bajo - 1]);
      colas[bajo] = ancla;
    }
    const cadena = [];
    for (let a = colas.at(-1); a; a = previa.get(a)) cadena.push(a);
    return cadena;
  }

  // Devuelve las posiciones (en palabras de la página) que ocupa el fragmento.
  function localizar(texto, pagina, indice) {
    const claves = palabrasDe(texto).map((p) => p.clave);
    const anclas = [];
    for (let i = 0; i + N_GRAMA <= claves.length; i++) {
      for (const pos of indice.get(claves.slice(i, i + N_GRAMA).join(" ")) || []) anclas.push({ i, pos });
    }
    if (!anclas.length) return [];
    anclas.sort((a, b) => a.pos - b.pos);

    // Tramo de la página con más coincidencias distintas: descarta las repeticiones
    // sueltas (titulares relacionados, entradillas duplicadas).
    const ancho = claves.length * 1.5 + 20;
    const cuenta = new Map();
    let mejor = { distintas: 0, desde: 0, hasta: 0 };
    for (let desde = 0, hasta = 0; hasta < anclas.length; hasta++) {
      cuenta.set(anclas[hasta].i, (cuenta.get(anclas[hasta].i) || 0) + 1);
      while (anclas[hasta].pos - anclas[desde].pos > ancho) {
        const resto = cuenta.get(anclas[desde].i) - 1;
        if (resto) cuenta.set(anclas[desde].i, resto);
        else cuenta.delete(anclas[desde].i);
        desde++;
      }
      if (cuenta.size > mejor.distintas) mejor = { distintas: cuenta.size, desde, hasta };
    }

    const halladas = new Set();
    const cubiertas = new Set();
    for (const { i, pos } of enOrden(anclas.slice(mejor.desde, mejor.hasta + 1))) {
      for (let k = 0; k < N_GRAMA; k++) { halladas.add(pos + k); cubiertas.add(i + k); }
    }
    if (cubiertas.size < claves.length * MIN_COINCIDENCIA) return [];

    const posiciones = [...halladas].sort((a, b) => a - b);
    const completas = [];
    posiciones.forEach((pos, k) => {
      const previa = posiciones[k - 1];
      if (k && pos - previa - 1 <= HUECO_MAX && pagina.palabras[previa].bloque === pagina.palabras[pos].bloque) {
        for (let j = previa + 1; j < pos; j++) completas.push(j);
      }
      completas.push(pos);
    });
    return completas;
  }

  // Un Range por cada nodo de texto que abarca el tramo [desde, hasta] de palabras.
  function rangosDe(pagina, desde, hasta) {
    const inicio = pagina.palabras[desde].inicio;
    const fin = pagina.palabras[hasta].fin;
    const rangos = [];
    for (let k = pagina.palabras[desde].nodo; k < pagina.nodos.length && pagina.nodos[k].inicio < fin; k++) {
      const { nodo, inicio: base } = pagina.nodos[k];
      const a = Math.max(0, inicio - base);
      const b = Math.min(nodo.data.length, fin - base);
      if (a >= b || !nodo.data.slice(a, b).trim()) continue;
      const rango = new Range();
      rango.setStart(nodo, a);
      rango.setEnd(nodo, b);
      rangos.push(rango);
    }
    return rangos;
  }

  // ---- Interfaz -----------------------------------------------------------------

  function crear(etiqueta, clase, texto) {
    const el = document.createElement(etiqueta);
    if (clase) el.className = clase;
    if (texto) el.textContent = texto;
    return el;
  }

  function recortar(texto, max = 320) {
    return texto.length <= max ? texto : texto.slice(0, max).replace(/\s+\S*$/, "") + "…";
  }

  function detalleDe(f) {
    const cabecera = crear("div", "cabecera");
    cabecera.append(crear("span", "", "Parte " + f.numero));
    if (ETIQUETA[f.veredicto]) {
      const conf = f.probabilidad != null ? " · " + (f.probabilidad * 100).toFixed(0) + "%" : "";
      cabecera.append(crear("span", "veredicto " + f.veredicto, ETIQUETA[f.veredicto] + conf));
    }
    const cuerpo = crear("div", "cuerpo");
    cuerpo.append(crear("p", "rotulo", "Lo que dice el corpus"));
    for (const ev of f.evidencias || []) {
      const bloque = crear("div", "evidencia");
      bloque.append(crear("div", "cita", ev.cita), crear("blockquote", "", recortar(ev.texto || "")));
      if (/^https?:\/\//i.test(ev.url || "")) {
        const enlace = crear("a", "", "Ver documento ↗");
        enlace.href = ev.url;
        enlace.target = "_blank";
        enlace.rel = "noopener noreferrer";
        bloque.append(enlace);
      }
      cuerpo.append(bloque);
    }
    return [cabecera, cuerpo];
  }

  function resaltar(fragmentos) {
    window.vvResaltado.quitar();
    if (!fragmentos.length) return 0;

    const pagina = leerPagina();
    const indice = indiceNgramas(pagina.palabras);
    // Los fragmentos se solapan: cada palabra queda en el de mayor IVR.
    const duena = new Map();
    fragmentos.map((f, k) => ({ k, ivr: f.ivr, posiciones: localizar(f.texto, pagina, indice) }))
      .sort((a, b) => a.ivr - b.ivr)
      .forEach(({ k, posiciones }) => posiciones.forEach((pos) => duena.set(pos, k)));

    const partes = new Map(); // índice del fragmento -> rangos
    const orden = [...duena.keys()].sort((a, b) => a - b);
    for (let i = 0; i < orden.length;) {
      const k = duena.get(orden[i]);
      let j = i;
      while (j + 1 < orden.length && orden[j + 1] === orden[j] + 1 && duena.get(orden[j + 1]) === k
             && pagina.palabras[orden[j + 1]].bloque === pagina.palabras[orden[j]].bloque) j++;
      if (!partes.has(k)) partes.set(k, []);
      partes.get(k).push(...rangosDe(pagina, orden[i], orden[j]));
      i = j + 1;
    }
    if (partes.size) mostrarPartes(fragmentos, partes);
    return partes.size;
  }

  function mostrarPartes(fragmentos, partes) {
    const claves = [...partes.keys()].sort((a, b) => a - b);
    const porNodo = new Map(); // nodo de texto -> [{rango, k}]
    const colores = { "vv-par": new Highlight(), "vv-impar": new Highlight() };
    claves.forEach((k, orden) => {
      for (const rango of partes.get(k)) {
        colores[orden % 2 ? "vv-impar" : "vv-par"].add(rango);
        const nodo = rango.startContainer;
        if (!porNodo.has(nodo)) porNodo.set(nodo, []);
        porNodo.get(nodo).push({ rango, k });
      }
    });
    for (const [nombre, h] of Object.entries(colores)) CSS.highlights.set(nombre, h);

    const anfitrion = crear("div");
    const raiz = anfitrion.attachShadow({ mode: "open" });
    const hoja = new CSSStyleSheet();
    hoja.replaceSync(ESTILO);
    raiz.adoptedStyleSheets = [hoja];

    const ventana = crear("div", "ventana");
    ventana.hidden = true;
    ventana.tabIndex = -1;
    ventana.setAttribute("role", "dialog");
    ventana.setAttribute("aria-label", "Citas del corpus");
    const barra = crear("div", "barra");
    const siguiente = crear("button", "", "Siguiente");
    const cerrar = crear("button", "", "Quitar");
    barra.append(crear("span", "", claves.length === 1
      ? "1 parte coincide con el corpus" : claves.length + " partes coinciden con el corpus"), siguiente, cerrar);
    raiz.append(ventana, barra);
    document.documentElement.append(anfitrion);

    let actual = null;
    let temporizador = null;
    let ultimaVista = -1;

    function ocultar() {
      clearTimeout(temporizador);
      temporizador = null;
      ventana.hidden = true;
      actual = null;
      CSS.highlights.delete("vv-activa");
    }

    function mostrar(k, linea, x) {
      clearTimeout(temporizador);
      temporizador = null;
      if (k === actual) return;
      actual = k;
      ventana.replaceChildren(...detalleDe(fragmentos[k]));
      ventana.hidden = false;
      ventana.scrollTop = 0;
      const activa = new Highlight(...partes.get(k));
      activa.priority = 1;
      CSS.highlights.set("vv-activa", activa);

      // Debajo de la línea si cabe; si no, del lado con más espacio.
      ventana.style.maxHeight = "";
      const natural = Math.min(ventana.offsetHeight, innerHeight * 0.6);
      const libreAbajo = innerHeight - linea.bottom - 16;
      const libreArriba = linea.top - 16;
      const abajo = natural <= libreAbajo || libreAbajo >= libreArriba;
      const alto = Math.max(80, Math.min(natural, abajo ? libreAbajo : libreArriba));
      ventana.style.maxHeight = alto + "px";
      ventana.style.top = (abajo ? linea.bottom + 6 : linea.top - 6 - alto) + "px";
      ventana.style.left = Math.max(10, Math.min(x - ventana.offsetWidth / 2, innerWidth - ventana.offsetWidth - 10)) + "px";
    }

    // Parte que hay exactamente bajo el cursor, con el rectángulo de su línea.
    function parteEn(x, y) {
      const caret = document.caretRangeFromPoint(x, y);
      for (const { rango, k } of (caret && porNodo.get(caret.startContainer)) || []) {
        for (const r of rango.getClientRects()) {
          if (x >= r.left && x <= r.right && y >= r.top - 2 && y <= r.bottom + 2) return { k, linea: r };
        }
      }
      return null;
    }

    const control = new AbortController();
    const oir = (objetivo, evento, fn, extra) =>
      objetivo.addEventListener(evento, fn, { signal: control.signal, passive: true, ...extra });

    oir(document, "mousemove", (e) => {
      if (e.composedPath().includes(anfitrion)) {
        clearTimeout(temporizador);
        temporizador = null;
        return;
      }
      const parte = parteEn(e.clientX, e.clientY);
      if (parte) mostrar(parte.k, parte.linea, e.clientX);
      // Margen para llevar el cursor del texto a la ventana.
      else if (actual !== null && !temporizador) temporizador = setTimeout(ocultar, 250);
    });
    oir(document, "keydown", (e) => { if (e.key === "Escape") ocultar(); });
    oir(document, "scroll", (e) => { if (e.target !== anfitrion) ocultar(); }, { capture: true });
    // En sitios que cambian de noticia sin recargar, el resaltado deja de valer.
    const ruta = location.pathname;
    if (window.navigation) {
      oir(window.navigation, "currententrychange", () => { if (location.pathname !== ruta) quitar(); });
    }

    siguiente.addEventListener("click", () => {
      ultimaVista = (ultimaVista + 1) % claves.length;
      const k = claves[ultimaVista];
      const rango = partes.get(k)[0];
      rango.startContainer.parentElement.scrollIntoView({ block: "center", behavior: "instant" });
      // El evento scroll llega después y cerraría la ventana: se abre tras él.
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const linea = rango.getClientRects()[0];
        if (linea) { mostrar(k, linea, linea.left + linea.width / 2); ventana.focus({ preventScroll: true }); }
      }));
    });
    cerrar.addEventListener("click", quitar);

    function quitar() {
      control.abort();
      ocultar();
      for (const nombre of Object.keys(colores)) CSS.highlights.delete(nombre);
      anfitrion.remove();
      window.vvResaltado.quitar = () => {};
    }
    window.vvResaltado.quitar = quitar;
  }

  window.vvResaltado = { resaltar, quitar: () => {} };
})();
