// Pantalla de configuración: guarda la URL del servidor en chrome.storage.local.
//
// La extensión no trae una dirección fija: cada instalación (diócesis, prueba
// local) apunta a su propio servidor.

const API_POR_DEFECTO = "http://127.0.0.1:8000";

const $ = (id) => document.getElementById(id);

function aviso(texto, tipo) {
  const el = $("aviso");
  el.textContent = texto;
  el.className = "aviso " + tipo;
}

function normalizar(url) {
  return (url || "").trim().replace(/\/+$/, "");
}

// Carga el valor guardado (o el de por defecto).
chrome.storage.local.get({ apiBase: API_POR_DEFECTO }, (datos) => {
  $("servidor").value = datos.apiBase || API_POR_DEFECTO;
});

$("btnGuardar").onclick = () => {
  const url = normalizar($("servidor").value);
  if (!/^https?:\/\/.+/.test(url)) {
    aviso("La URL debe empezar con http:// o https://", "error");
    return;
  }
  chrome.storage.local.set({ apiBase: url }, () => {
    $("servidor").value = url;
    aviso("Guardado: " + url, "ok");
  });
};

$("btnProbar").onclick = async () => {
  const url = normalizar($("servidor").value) || API_POR_DEFECTO;
  aviso("Probando " + url + " …", "ok");
  try {
    const resp = await fetch(url + "/health", { cache: "no-store" });
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const d = await resp.json();
    if (d.ok) {
      aviso(
        "Conexión correcta. Modelo listo · JEV " + (d.jev ? "activo" : "inactivo") +
        " · corpus admin " + d.corpus_admin_fragmentos + " fragmentos.", "ok"
      );
    } else {
      aviso("El servidor responde pero el modelo no está entrenado (modelo_rf=false).", "error");
    }
  } catch (e) {
    aviso("No se pudo conectar: " + e.message + ". Revisá la URL y que el servidor esté corriendo.", "error");
  }
};
