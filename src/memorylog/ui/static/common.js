"use strict";

const CSRF = document.querySelector('meta[name="csrf-token"]').content;

async function api(path, options = {}) {
  const { background, ...rest } = options;
  const opts = { credentials: "same-origin", ...rest };
  if (background) opts.headers = { ...(opts.headers || {}), "X-Background": "1" };
  if (opts.method && opts.method !== "GET") {
    opts.headers = { "Content-Type": "application/json", "X-CSRF-Token": CSRF, ...(opts.headers || {}) };
  }
  const res = await fetch(path, opts);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : await res.text();
  if (!res.ok && res.status !== 422) {
    throw new Error(typeof body === "string" ? body : body.detail || res.statusText);
  }
  return { status: res.status, body };
}

const NATIVE_INTERACTIVE = new Set(["a", "button", "input", "select", "textarea", "summary"]);

document.addEventListener("keydown", (ev) => {
  const t = ev.target;
  if (!(t instanceof HTMLElement) || t.dataset.kbdClick !== "1") return;
  if (ev.key === "Enter" || ev.key === " ") {
    ev.preventDefault();
    t.click();
  }
});

/** Page-level loading / error line at the top of <main>; empty message removes it. */
function setLoadStatus(message, isError = false) {
  let node = document.getElementById("load-status");
  if (!message) {
    if (node) node.remove();
    return;
  }
  if (!node) {
    node = el("p", { id: "load-status" });
    document.querySelector("main").prepend(node);
  }
  node.className = isError ? "load-error" : "loading";
  node.setAttribute("role", isError ? "alert" : "status");
  node.textContent = message;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) {
      node.addEventListener(k.slice(2), v);
      // Clickable rows/cards are reachable with Tab and activated with Enter/Space.
      if (k === "onclick" && !NATIVE_INTERACTIVE.has(tag)) {
        node.tabIndex = 0;
        node.dataset.kbdClick = "1";
      }
    }
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function hhmm(ts) {
  return new Date(ts).toLocaleTimeString("es-ES", { hour: "2-digit", minute: "2-digit" });
}

function hhmmss(ts) {
  return new Date(ts).toLocaleTimeString("es-ES", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function duration(ms) {
  const s = Math.round(ms / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.round(s / 60);
  if (m < 60) return `${m}m`;
  return `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}m`;
}

// Ten clearly distinct categorical colours, assigned by rank (most used app first),
// so the apps you use most never share a look-alike colour. The rest: "Otras".
const PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2",
  "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#a0cbe8"];
const OTHER_COLOR = "#8a8a93";
const TOP_APPS = 7;

function rankColors(ranked) {
  const map = new Map();
  ranked.slice(0, TOP_APPS).forEach((app, i) => map.set(app, PALETTE[i % PALETTE.length]));
  return map;
}

function appColor(name, colors) {
  return (colors && colors.get(name)) || OTHER_COLOR;
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function prettyApp(name) {
  return (name || "?").replace(/\.exe$/i, "");
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(1)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

async function copyText(text, btn, okLabel = "¡Copiado!") {
  const prev = btn ? btn.textContent : "";
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = el("textarea", { class: "sr-copy" });
      ta.value = text;
      document.body.append(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    if (btn) {
      btn.textContent = okLabel;
      setTimeout(() => { btn.textContent = prev; }, 1600);
    }
    return true;
  } catch (e) {
    if (btn) {
      btn.textContent = "Error al copiar";
      setTimeout(() => { btn.textContent = prev; }, 1600);
    }
    return false;
  }
}

/** Render FTS snippets "…[term]…" with <mark>, without innerHTML. */
function highlighted(snippet) {
  const frag = document.createDocumentFragment();
  const parts = String(snippet).split(/\[([^\]]*)\]/);
  parts.forEach((part, i) => frag.append(i % 2 ? el("mark", { text: part }) : document.createTextNode(part)));
  return frag;
}

/** Mirror the tray icon: green active, purple in a meeting, gray paused or stopped. */
function setFavicon(state) {
  const link = document.getElementById("favicon");
  const href = `/icon/${state}.png`;
  if (link && link.getAttribute("href") !== href) link.setAttribute("href", href);
}

function refreshStatus() {
  const node = document.getElementById("status");
  api("/api/status", { background: true })
    .then(({ body }) => {
      const pending = body.audio_pending ? ` · audio: ${body.audio_pending} pendientes` : "";
      const ocrPending = body.ocr && body.ocr.pending ? ` · OCR: ${body.ocr.pending} pendientes` : "";
      const paused = body.daemon_active && body.state === "paused";
      const label = !body.daemon_active
        ? "Colector sin actividad reciente"
        : paused
          ? "En pausa"
          : "Colector activo";
      node.textContent = label + pending + ocrPending;
      node.className = "status " + (!body.daemon_active ? "off" : paused ? "paused" : "ok");
      setFavicon(!body.daemon_active || paused ? "paused" : body.meeting_active ? "meeting" : "active");
    })
    .catch(() => {
      node.textContent = "Sin conexión";
      node.className = "status off";
      setFavicon("paused");
    });
}
refreshStatus();
setInterval(refreshStatus, 30000);

const SPEAKER_COLORS = ["#6c5ce7", "#00897b", "#d84315", "#1e88e5", "#8e24aa", "#c07800", "#ad1457", "#2e7d32"];

function speakerColor(key) {
  const s = String(key || "");
  let hash = 0;
  for (let i = 0; i < s.length; i++) hash = ((hash << 5) - hash + s.charCodeAt(i)) | 0;
  return SPEAKER_COLORS[Math.abs(hash) % SPEAKER_COLORS.length];
}

async function openSpeakerPicker(opts) {
  const {
    segmentIds = [],
    currentSpeaker = null,
    currentSpeakerId = null,
    clusterLabel = null,
    clusterSegmentIds = [],
    reidentifyRange = null,
    reidentifyAllDefault = false,
    speakers: providedSpeakers = null,
    onSaved = null,
  } = opts || {};
  if (!segmentIds.length) return;

  let speakers = providedSpeakers;
  if (!Array.isArray(speakers)) {
    try {
      const { body } = await api("/api/speakers");
      speakers = body.speakers || [];
    } catch (_) {
      speakers = [];
    }
  }

  const prev = document.querySelector(".speaker-modal-backdrop");
  if (prev) prev.remove();

  const existingSel = el("select", { id: "sp-pick-select" },
    el("option", { value: "", text: "— Nueva persona —" }),
    ...speakers.map((sp) => el("option", {
      value: String(sp.id),
      text: `${sp.name} (${sp.sample_count} muestra${sp.sample_count === 1 ? "" : "s"})`,
      selected: currentSpeakerId && sp.id === currentSpeakerId,
    })),
  );
  const newInput = el("input", {
    type: "text",
    maxlength: "60",
    placeholder: "Nombre (ej. Carlos, Ibai, Ana…)",
  });
  existingSel.addEventListener("change", () => {
    if (existingSel.value) newInput.value = "";
  });
  newInput.addEventListener("input", () => {
    if (newInput.value.trim()) existingSel.value = "";
  });

  const applyClusterCb = clusterSegmentIds.length > 1
    ? el("input", { type: "checkbox", checked: true })
    : null;
  const enrollCb = el("input", { type: "checkbox", checked: true });
  const reidCb = el("input", { type: "checkbox", checked: Boolean(reidentifyRange || reidentifyAllDefault) });
  const statusEl = el("div", { class: "muted", role: "status" });

  const saveBtn = el("button", { type: "submit", class: "primary", text: "Guardar" });
  const cancelBtn = el("button", { type: "button", class: "btn-subtle", text: "Cancelar" });
  const unassignBtn = currentSpeakerId
    ? el("button", { type: "button", class: "btn-subtle danger-text", text: "Quitar etiqueta" })
    : null;

  function closeModal() {
    document.removeEventListener("keydown", onKey);
    backdrop.remove();
  }
  function onKey(ev) {
    if (ev.key === "Escape") closeModal();
  }
  document.addEventListener("keydown", onKey);
  cancelBtn.addEventListener("click", closeModal);

  const headingLabel = clusterLabel || currentSpeaker || "este segmento";
  const form = el("form", { class: "speaker-modal-form" },
    el("label", { class: "field-stack" },
      el("span", { text: "Persona existente" }),
      existingSel,
    ),
    el("label", { class: "field-stack" },
      el("span", { text: "O crear nueva persona" }),
      newInput,
    ),
    applyClusterCb ? el("label", { class: "check-row" },
      applyClusterCb,
      el("span", { text: `Aplicar a los ${clusterSegmentIds.length} tramos de «${clusterLabel}»` }),
    ) : null,
    el("label", { class: "check-row" },
      enrollCb,
      el("span", { text: "Guardar vector de voz para reconocerla automáticamente" }),
    ),
    el("label", { class: "check-row" },
      reidCb,
      el("span", {
        text: reidentifyRange
          ? "Re-identificar automáticamente el resto de la llamada"
          : "Re-identificar historial sin etiquetar con esta voz",
      }),
    ),
    statusEl,
    el("div", { class: "speaker-modal-actions" },
      saveBtn,
      unassignBtn,
      cancelBtn,
    ),
  );

  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const selId = existingSel.value ? Number(existingSel.value) : null;
    const newName = newInput.value.trim();
    if (!selId && !newName) {
      statusEl.textContent = "Elige una persona o escribe un nombre.";
      statusEl.className = "fail";
      return;
    }
    const targetIds = (applyClusterCb && applyClusterCb.checked) ? clusterSegmentIds : segmentIds;
    saveBtn.disabled = true;
    statusEl.textContent = "Guardando…";
    statusEl.className = "muted";
    try {
      const payload = {
        segment_ids: targetIds,
        enroll: enrollCb.checked,
      };
      if (selId) payload.speaker_id = selId;
      else payload.speaker_name = newName;
      if (reidCb.checked) {
        if (reidentifyRange) {
          payload.reidentify_start = reidentifyRange[0];
          payload.reidentify_end = reidentifyRange[1];
        } else {
          payload.reidentify_all = true;
        }
      }
      const { status, body } = await api("/api/speakers/assign", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (status === 200 && body.ok) {
        closeModal();
        if (onSaved) await onSaved(body);
      } else {
        saveBtn.disabled = false;
        statusEl.textContent = body.detail || "No se pudo guardar.";
        statusEl.className = "fail";
      }
    } catch (e) {
      saveBtn.disabled = false;
      statusEl.textContent = e.message || "Error al guardar.";
      statusEl.className = "fail";
    }
  });

  if (unassignBtn) {
    unassignBtn.addEventListener("click", async () => {
      unassignBtn.disabled = true;
      statusEl.textContent = "Quitando etiqueta…";
      statusEl.className = "muted";
      try {
        const { status, body } = await api("/api/speakers/assign", {
          method: "POST",
          body: JSON.stringify({ segment_ids: segmentIds, unassign: true }),
        });
        if (status === 200 && body.ok) {
          closeModal();
          if (onSaved) await onSaved(body);
        } else {
          unassignBtn.disabled = false;
          statusEl.textContent = body.detail || "No se pudo quitar la etiqueta.";
          statusEl.className = "fail";
        }
      } catch (e) {
        unassignBtn.disabled = false;
        statusEl.textContent = e.message || "Error.";
        statusEl.className = "fail";
      }
    });
  }

  const modal = el("div", { class: "speaker-modal", role: "dialog", "aria-modal": "true" },
    el("h3", { text: `Identificar voz (${headingLabel})` }),
    form,
  );
  const backdrop = el("div", { class: "speaker-modal-backdrop" }, modal);
  backdrop.addEventListener("click", (ev) => {
    if (ev.target === backdrop) closeModal();
  });
  document.body.append(backdrop);
  if (!existingSel.value) newInput.focus();
}

let activeAudio = null;
let activeClipBtn = null;

function stopActiveClip() {
  if (activeAudio) {
    activeAudio.pause();
    activeAudio.src = "";
    activeAudio = null;
  }
  if (activeClipBtn) {
    activeClipBtn.textContent = "▶";
    activeClipBtn.setAttribute("aria-label", "Escuchar fragmento de voz");
    activeClipBtn.classList.remove("playing");
    activeClipBtn = null;
  }
}

function makeClipButton(clipId) {
  if (!clipId) return null;
  const btn = el("button", {
    type: "button",
    class: "clip-btn",
    title: "Escuchar fragmento de voz",
    "aria-label": "Escuchar fragmento de voz",
    text: "▶",
  });
  btn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    if (activeClipBtn === btn) {
      stopActiveClip();
      return;
    }
    stopActiveClip();
    const audio = new Audio(`/clip/${encodeURIComponent(String(clipId))}`);
    activeAudio = audio;
    activeClipBtn = btn;
    btn.textContent = "⏹";
    btn.setAttribute("aria-label", "Detener fragmento de voz");
    btn.classList.add("playing");
    const reset = () => {
      if (activeClipBtn === btn) stopActiveClip();
    };
    audio.addEventListener("ended", reset);
    audio.addEventListener("error", reset);
    audio.play().catch(reset);
  });
  return btn;
}
