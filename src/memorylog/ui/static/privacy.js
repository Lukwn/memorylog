"use strict";

// Privacy purge: dry-run first, then an explicit typed confirmation.
const form = document.getElementById("purge-form");
const resultEl = document.getElementById("purge-result");
const titleEl = document.getElementById("purge-title");
const listEl = document.getElementById("purge-list");
const confirmBox = document.getElementById("purge-confirm");
const confirmInput = document.getElementById("purge-confirm-text");
const applyBtn = document.getElementById("purge-apply");
const previewBtn = document.getElementById("purge-preview");
const errorEl = document.getElementById("purge-error");

let lastFilters = null;

function filters() {
  const value = (id) => document.getElementById(id).value.trim() || null;
  return {
    start: value("purge-from"),
    end: value("purge-to"),
    process: value("purge-process"),
    pattern: value("purge-pattern"),
  };
}

function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = !message;
}

function renderSummary(s, applied) {
  const rows = [
    ["Sesiones de ventana", s.sessions],
    ["Capturas", s.screenshots],
    ["Segmentos de audio", s.audio_segments],
    ["Reuniones", s.meetings],
    ["Entradas de búsqueda", s.fts_rows],
    ["Ficheros en disco", s.files_removed],
  ];
  if (applied) rows.push(["Markdown regenerados", s.markdown_rewritten]);
  if (s.days && s.days.length) rows.push(["Días afectados", s.days.join(", ")]);
  listEl.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })]));
  resultEl.hidden = false;
}

async function run(apply) {
  showError("");
  const body = apply ? { ...lastFilters, apply: true, confirm: confirmInput.value.trim() } : filters();
  previewBtn.disabled = true;
  applyBtn.disabled = true;
  titleEl.textContent = apply ? "Borrando…" : "Simulando…";
  try {
    const { status, body: data } = await api("/api/privacy/purge", {
      method: "POST",
      body: JSON.stringify(body),
    });
    if (status !== 200) throw new Error(data.detail || "No se pudo completar la operación.");
    const total = data.sessions + data.screenshots + data.audio_segments + data.meetings + data.files_removed;
    if (apply) {
      titleEl.textContent = "Borrado completado";
      confirmBox.hidden = true;
      lastFilters = null;
    } else if (total === 0 && !data.fts_rows) {
      titleEl.textContent = "Sin coincidencias para estos filtros";
      confirmBox.hidden = true;
      lastFilters = null;
    } else {
      titleEl.textContent = "Se borraría:";
      lastFilters = body;
      confirmBox.hidden = false;
      confirmInput.value = "";
    }
    renderSummary(data, apply);
  } catch (err) {
    titleEl.textContent = "Resultado";
    showError(err.message);
  } finally {
    previewBtn.disabled = false;
    applyBtn.disabled = confirmInput.value.trim() !== "BORRAR" || !lastFilters;
  }
}

form.addEventListener("submit", (ev) => {
  ev.preventDefault();
  run(false);
});
form.addEventListener("input", () => {
  // Changing a filter invalidates the previous simulation.
  lastFilters = null;
  confirmBox.hidden = true;
});
confirmInput.addEventListener("input", () => {
  applyBtn.disabled = confirmInput.value.trim() !== "BORRAR" || !lastFilters;
});
applyBtn.addEventListener("click", () => run(true));
