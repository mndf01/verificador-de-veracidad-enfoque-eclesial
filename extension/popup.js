// Popup de la extensión de Chrome.
//
// Envía la URL de la pestaña activa (o una afirmación escrita) al servidor local
// (http://127.0.0.1:8000) y muestra el veredicto combinado (RF + JEV).
//
// El servidor debe estar corriendo:
//   .venv/bin/uvicorn src.api.servidor:app --host 127.0.0.1 --port 8000

const API = "http://127.0.0.1:8000";

const estado = document.getElementById("estado");
const btnUrl = document.getElementById("btn-url");
const btnPremisa = document.getElementById("btn-premisa");
const texto = document.getElementById("premisa");
const resultado = document.getElementById("resultado");

function setEstado(msg, tipo) {
  estado.textContent = msg;
  estado.className = "estado" + (tipo ? " " + tipo : "");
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

async function evaluar(body) {
  setEstado("Evaluando…", "cargando");
  btnUrl.disabled = btnPremisa.disabled = true;
  try {
    const resp = await fetch(API + "/evaluar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      throw new Error("HTTP " + resp.status);
    }
    const data = await resp.json();
    if (!data.ok) {
      setEstado((data.errores || ["error desconocido"]).join(" · "), "error");
      return;
    }
    setEstado("Listo.");
    mostrarResultado(data);
  } catch (e) {
    setEstado("No se pudo conectar al servidor local (¿está corriendo uvicorn?). " + e.message, "error");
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
