// Popup de la extensión de Chrome.
//
// Envía la URL de la pestaña activa (o una afirmación escrita) al servidor del
// verificador y muestra el veredicto combinado (RF + JEV) con estrellas.
//
// La dirección del servidor se configura en options.html (chrome.storage.local).

const API_POR_DEFECTO = "http://127.0.0.1:8000";
let API = API_POR_DEFECTO;

// Carga la URL configurada, sin barra final.
chrome.storage.local.get({ apiBase: API_POR_DEFECTO }, (d) => {
  API = String(d.apiBase || API_POR_DEFECTO).replace(/\/+$/, "");
});

const estado = document.getElementById("estado");
const btnUrl = document.getElementById("btn-url");
const btnPremisa = document.getElementById("btn-premisa");
const texto = document.getElementById("premisa");
const resultado = document.getElementById("resultado");

function setEstado(msg, tipo) {
  estado.textContent = msg;
  estado.className = "estado" + (tipo ? " " + tipo : "");
  // Al evaluar o fallar se oculta el veredicto anterior: no corresponde a lo nuevo.
  if (tipo) resultado.hidden = true;
}

function veredictoLabel(v) {
  return { proximo: "PRÓXIMO AL CORPUS", distante: "DISTANTE DEL CORPUS",
           no_definido: "NO DEFINIDO" }[v] || (v || "—").toUpperCase();
}

function mostrarResultado(d) {
  resultado.hidden = false;
  const v = document.getElementById("veredicto");
  v.textContent = veredictoLabel(d.veredicto);
  v.className = "veredicto " + d.veredicto;

  // Estrellas: la regla la calcula el servidor (fuente única de verdad).
  pintarEstrellas(d);

  const conf = document.getElementById("confianza");
  conf.textContent = d.probabilidad != null
    ? "Confianza combinada: " + (d.probabilidad * 100).toFixed(0) + "%"
    : "";

  const jev = document.getElementById("jev");
  if (d.jev && d.jev.disponible) {
    const p = { pertenece: "sí pertenece", no_pertenece: "no pertenece", duda: "dudoso" }[d.jev.pertenece_alcuerpo] || "—";
    jev.textContent = "JEV: " + p + " al corpus" +
      (d.jev.confianza != null ? " · confianza " + (d.jev.confianza * 100).toFixed(0) + "%" : "");
  } else {
    jev.textContent = "JEV no disponible (solo Random Forest)";
  }

  const lista = document.getElementById("evidencias");
  lista.innerHTML = "";
  (d.evidencias || []).forEach(function (ev) {
    const li = document.createElement("li");
    li.textContent = (ev.cita || "—") + (ev.ivr != null ? " · IVR " + ev.ivr.toFixed(2) : "");
    lista.appendChild(li);
  });
}

function pintarEstrellas(d) {
  // Usa los valores del servidor; si no vinieran, los calcula localmente igual.
  const max = d.estrellas_max || 5;
  const n = (typeof d.estrellas === "number") ? d.estrellas : estrellasLocal(d.veredicto, d.probabilidad);
  const etiqueta = d.etiqueta_respaldo || ETIQUETA_RESPALDO[d.veredicto] || "";

  const cont = document.getElementById("estrellas");
  cont.innerHTML = "";
  for (let i = 0; i < max; i++) {
    const s = document.createElement("span");
    s.textContent = i < n ? "★" : "☆";
    s.className = i < n ? "llena" : "vacia";
    cont.appendChild(s);
  }
  const lbl = document.createElement("span");
  lbl.className = "etiqueta";
  lbl.textContent = etiqueta;
  cont.appendChild(lbl);
}

const ETIQUETA_RESPALDO = {
  proximo: "Respaldo alto en el corpus",
  distante: "Respaldo bajo en el corpus",
  no_definido: "Sin base en el corpus",
};

// Misma regla que src/presentacion.py (solo se usa si el servidor no la envía).
function estrellasLocal(clase, confianza) {
  const rango = { proximo: [4, 5], distante: [2, 3], no_definido: [1, 1] }[clase];
  if (!rango) return 1;
  const umbral = { proximo: 0.80, distante: 0.65 }[clase];
  const conf = Number(confianza);
  return (umbral != null && conf >= umbral) ? rango[1] : rango[0];
}

async function evaluar(body) {
  setEstado("Evaluando…", "cargando");
  btnUrl.disabled = btnPremisa.disabled = true;
  try {
    let resp;
    try {
      resp = await fetch(API + "/evaluar", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (e) {
      setEstado("No se pudo conectar con " + API + ". Revisá la configuración del servidor.", "error");
      return;
    }
    if (!resp.ok) {
      const cuerpo = await resp.json().catch(() => ({}));
      const detalle = typeof cuerpo.detail === "string" ? ": " + cuerpo.detail : "";
      setEstado("El servidor respondió con un error (HTTP " + resp.status + ")" + detalle, "error");
      return;
    }
    const data = await resp.json();
    if (!data.ok) {
      setEstado((data.errores || ["error desconocido"]).join(" · "), "error");
      return;
    }
    setEstado("Listo.");
    mostrarResultado(data);
  } catch (e) {
    setEstado("La respuesta del servidor no es válida. Revisá que la URL configurada sea la del verificador.", "error");
  } finally {
    btnUrl.disabled = btnPremisa.disabled = false;
  }
}

btnUrl.addEventListener("click", async function () {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.url) {
    setEstado("No se pudo leer la URL de la pestaña activa.", "error");
    return;
  }
  await evaluar({ url: tab.url });
});

btnPremisa.addEventListener("click", async function () {
  const p = texto.value.trim();
  if (!p) {
    setEstado("Escribe una afirmación o usa la URL de la pestaña.", "error");
    return;
  }
  await evaluar({ premisa: p });
});

// Abre la pantalla de configuración (URL del servidor).
const btnConfig = document.getElementById("abrirConfig");
if (btnConfig) {
  btnConfig.onclick = () => chrome.runtime.openOptionsPage();
}
