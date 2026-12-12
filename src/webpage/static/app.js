// Comportamiento del redactor del chat. Todo lo demás lo hace HTMX.
(() => {
  const chat = document.getElementById("chat");
  const form = document.getElementById("form-mensaje");
  const entrada = document.getElementById("entrada");
  const bienvenida = document.getElementById("bienvenida");
  const archivoPdf = document.getElementById("archivo-pdf");
  if (!form || !entrada) return;

  const ajustarAltura = () => {
    entrada.style.height = "auto";
    entrada.style.height = `${entrada.scrollHeight}px`;
  };
  const bajar = () => chat.scrollTo({ top: chat.scrollHeight, behavior: "smooth" });

  entrada.addEventListener("input", ajustarAltura);

  // Enter envía; Shift+Enter inserta una nueva línea.
  entrada.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (entrada.value.trim()) form.requestSubmit();
    }
  });

  // Ejemplos de la bienvenida: rellenan el cuadro de texto.
  document.querySelectorAll("[data-ejemplo]").forEach((btn) =>
    btn.addEventListener("click", () => {
      entrada.value = btn.dataset.ejemplo;
      ajustarAltura();
      entrada.focus();
    })
  );

  // Al enviar: limpia el cuadro y oculta la bienvenida.
  form.addEventListener("htmx:beforeRequest", () => {
    bienvenida?.remove();
  });
  form.addEventListener("htmx:afterRequest", (e) => {
    if (e.detail.successful) {
      form.reset();
      ajustarAltura();
      entrada.focus();
    }
  });

  // Subida de PDF: oculta la bienvenida y permite volver a elegir el mismo archivo.
  document.body.addEventListener("htmx:beforeRequest", (e) => {
    if (e.detail.elt?.id === "form-pdf") bienvenida?.remove();
  });
  document.body.addEventListener("htmx:afterRequest", (e) => {
    if (e.detail.elt?.id === "form-pdf" && archivoPdf) archivoPdf.value = "";
  });

  // Cada vez que llega contenido nuevo al chat, desplaza hasta el final.
  document.body.addEventListener("htmx:afterSwap", bajar);

  // ---- Ventana emergente de las partes resaltadas ----------------------------
  // Pasar el cursor (o tocar / enfocar con teclado) una parte resaltada muestra su
  // detalle, que viene en un <template> dentro del mismo resultado. Un clic la fija.
  const popover = document.getElementById("popover-premisa");
  let marcaActual = null;
  let fijada = false;
  let temporizador = null;

  const marcasDe = (marca) =>
    document.querySelectorAll(`.marca[data-detalle="${marca.dataset.detalle}"]`);

  const ubicar = (marca, x, y) => {
    // Línea del tramo bajo el cursor (un tramo largo ocupa varias líneas).
    const lineas = [...marca.getClientRects()];
    const linea = lineas.find((r) => y >= r.top && y <= r.bottom) || lineas[0] || marca.getBoundingClientRect();
    const margen = 10;
    const separacion = 8;
    // Debajo de la línea si cabe; si no, del lado con más espacio, recortando la altura.
    const espacioAbajo = window.innerHeight - linea.bottom - separacion - margen;
    const espacioArriba = linea.top - separacion - margen;
    popover.style.maxHeight = "";
    const altoNatural = Math.min(popover.scrollHeight, window.innerHeight * 0.6);
    const abajo = altoNatural <= espacioAbajo || espacioAbajo >= espacioArriba;
    const alto = Math.min(altoNatural, abajo ? espacioAbajo : espacioArriba);
    popover.style.maxHeight = `${alto}px`;

    const ancho = popover.offsetWidth;
    const izq = Math.min(Math.max(margen, (x ?? linea.left) - ancho / 2), window.innerWidth - ancho - margen);
    popover.style.left = `${izq}px`;
    popover.style.top = `${abajo ? linea.bottom + separacion : linea.top - separacion - alto}px`;
  };

  const mostrar = (marca, x, y) => {
    clearTimeout(temporizador);
    if (marcaActual !== marca) {
      const plantilla = document.getElementById(marca.dataset.detalle);
      if (!plantilla) return;
      ocultar(true);
      popover.replaceChildren(plantilla.content.cloneNode(true));
      popover.scrollTop = 0;
      marcaActual = marca;
      marcasDe(marca).forEach((m) => m.classList.add("activa"));
    }
    popover.classList.remove("hidden");
    ubicar(marca, x, y);
  };

  function ocultar(inmediato = false) {
    clearTimeout(temporizador);
    const hacer = () => {
      popover.classList.add("hidden");
      if (marcaActual) marcasDe(marcaActual).forEach((m) => m.classList.remove("activa"));
      marcaActual = null;
      fijada = false;
    };
    if (inmediato) hacer();
    else temporizador = setTimeout(hacer, 180);
  }

  if (popover) {
    // mousemove (no mouseover): si un desplazamiento ocultó la ventana con el cursor
    // quieto sobre una parte, basta mover el ratón para que vuelva a aparecer.
    document.addEventListener("mousemove", (e) => {
      const marca = e.target.closest?.(".marca");
      if (marca && !fijada && (marca !== marcaActual || popover.classList.contains("hidden"))) {
        mostrar(marca, e.clientX, e.clientY);
      } else if (marca || e.target.closest?.("#popover-premisa")) {
        clearTimeout(temporizador);
      }
    });
    document.addEventListener("mouseout", (e) => {
      const desde = e.target.closest?.(".marca, #popover-premisa");
      const hacia = e.relatedTarget?.closest?.(".marca, #popover-premisa");
      if (desde && !hacia && !fijada) ocultar();
    });
    document.addEventListener("click", (e) => {
      const marca = e.target.closest(".marca");
      if (marca) {
        if (fijada && marcaActual === marca) { ocultar(true); return; }
        fijada = false;
        mostrar(marca, e.clientX, e.clientY);
        fijada = true;
      } else if (!e.target.closest("#popover-premisa") && marcaActual) {
        ocultar(true);
      }
    });
    document.addEventListener("focusin", (e) => {
      const marca = e.target.closest?.(".marca");
      if (marca && !fijada) mostrar(marca);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && marcaActual) ocultar(true);
    });
    // Al desplazar el chat o el texto, la ventana quedaría flotando fuera de lugar.
    document.addEventListener("scroll", (e) => {
      if (marcaActual && !popover.contains(e.target)) ocultar(true);
    }, true);
  }

  // Errores de red / servidor: un aviso discreto en el propio chat.
  document.body.addEventListener("htmx:responseError", (e) => {
    const aviso = document.createElement("p");
    aviso.className = "text-center text-xs text-rose-700";
    aviso.textContent = `Error del servidor (${e.detail.xhr.status}). Vuelve a intentarlo.`;
    document.getElementById("mensajes")?.appendChild(aviso);
    e.detail.elt?.closest(".pendiente")?.remove();
    bajar();
  });
})();
