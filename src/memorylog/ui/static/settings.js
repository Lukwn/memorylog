"use strict";

const formEl = document.getElementById("settings-form");
const result = document.getElementById("save-result");
let original = {};

function inputFor(section, f) {
  const id = `f-${section}-${f.key}`;
  let input;
  if (f.type === "bool") {
    input = el("input", { type: "checkbox", id, checked: f.value ? true : null });
  } else if (f.type === "choice") {
    const labels = f.choice_labels || {};
    input = el("select", { id }, (f.choices || []).map((c) => el("option", {
      value: c,
      selected: c === f.value ? true : null,
      text: labels[c] || c,
    })));
  } else if (f.type === "list") {
    input = el("textarea", { id, spellcheck: "false" });
    input.value = (f.value || []).join("\n");
  } else if (f.type === "int" || f.type === "float") {
    input = el("input", { type: "number", id, step: f.type === "int" ? "1" : "any" });
    input.value = f.value;
  } else {
    input = el("input", { type: "text", id, spellcheck: "false" });
    input.value = f.value ?? "";
  }
  input.dataset.section = section;
  input.dataset.key = f.key;
  input.dataset.type = f.type;
  const desc = f.description ? el("div", { class: "field-desc muted", text: f.description }) : null;
  return el("div", { class: `field${f.type === "list" ? " wide" : ""}`, id: `wrap-${section}-${f.key}` },
    el("label", { for: id, text: f.label }), input, desc);
}

function valueOf(input) {
  const t = input.dataset.type;
  if (t === "bool") return input.checked;
  if (t === "int") {
    const s = input.value.trim();
    if (s === "") return null;
    const n = parseInt(s, 10);
    return Number.isNaN(n) ? s : n;
  }
  if (t === "float") {
    const s = input.value.trim();
    if (s === "") return null;
    const n = parseFloat(s);
    return Number.isNaN(n) ? s : n;
  }
  if (t === "list") return input.value.split("\n").map((s) => s.trim()).filter(Boolean);
  return input.value;
}

async function loadSettings() {
  const { body } = await api("/api/settings");
  document.getElementById("config-path").textContent = body.path;
  const warn = document.getElementById("settings-warning");
  if (warn) {
    if (body.warning) {
      warn.textContent = body.warning;
      warn.hidden = false;
    } else {
      warn.textContent = "";
      warn.hidden = true;
    }
  }
  formEl.replaceChildren();
  original = {};
  for (const s of body.sections) {
    const basic = s.fields.filter((f) => !f.advanced).map((f) => inputFor(s.name, f));
    const advFields = s.fields.filter((f) => f.advanced);
    const advBlock = advFields.length
      ? el("details", { class: "advanced" },
          el("summary", { text: `Opciones avanzadas (${advFields.length})` }),
          advFields.map((f) => inputFor(s.name, f)))
      : null;
    formEl.append(el("fieldset", {}, el("legend", { text: s.title }), basic, advBlock));
  }
  for (const input of formEl.querySelectorAll("[data-key]")) {
    original[`${input.dataset.section}.${input.dataset.key}`] = JSON.stringify(valueOf(input));
  }
}

async function save() {
  const changes = {};
  for (const input of formEl.querySelectorAll("[data-key]")) {
    const key = `${input.dataset.section}.${input.dataset.key}`;
    const v = valueOf(input);
    if (JSON.stringify(v) === original[key]) continue;
    (changes[input.dataset.section] ||= {})[input.dataset.key] = v;
  }
  formEl.querySelectorAll(".field.error").forEach((f) => f.classList.remove("error"));
  formEl.querySelectorAll(".err").forEach((e) => e.remove());
  if (!Object.keys(changes).length) {
    result.textContent = "No hay cambios.";
    result.className = "";
    return;
  }
  const { status, body } = await api("/api/settings", { method: "POST", body: JSON.stringify(changes) });
  if (status === 200 && body.ok) {
    result.textContent = "Guardado. El colector aplicará los cambios en unos segundos.";
    result.className = "ok";
    await loadSettings();
  } else {
    result.textContent = "No se ha guardado: revisa los campos marcados.";
    result.className = "fail";
    for (const e of body.errors || []) {
      const fullId = `wrap-${e.field.replaceAll(".", "-")}`;
      const parentId = `wrap-${e.field.split(".").slice(0, 2).join("-")}`;
      const wrap = document.getElementById(fullId) || document.getElementById(parentId);
      if (wrap) {
        wrap.classList.add("error");
        wrap.append(el("div", { class: "err", text: e.message }));
        const adv = wrap.closest("details.advanced");
        if (adv) adv.open = true;
      } else {
        result.textContent += ` (${e.field}: ${e.message})`;
      }
    }
  }
}

document.getElementById("save").addEventListener("click", () => save().catch((e) => {
  result.textContent = e.message;
  result.className = "fail";
}));
setLoadStatus("Cargando configuración…");
loadSettings()
  .then(() => setLoadStatus(""))
  .catch((e) => setLoadStatus(`No se pudo cargar la configuración: ${e.message}`, true));
