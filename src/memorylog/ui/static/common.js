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

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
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

async function refreshStatus() {
  const node = document.getElementById("status");
  try {
    const { body } = await api("/api/status", { background: true });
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
  } catch (e) {
    node.textContent = "Sin conexión";
    node.className = "status off";
  }
}
refreshStatus();
setInterval(refreshStatus, 30000);
