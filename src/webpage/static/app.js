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
