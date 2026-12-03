"use strict";

const DAY_NAMES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"];
// Locked time and gaps are not drawn (they would paint whole nights grey).
const STATE_NAMES = { idle: "inactivo", locked: "bloqueado", paused: "en pausa", excluded: "app excluida" };
const STATE_KEYS = { idle: "--idle", locked: null, paused: "--paused", excluded: "--excluded", gap: null };
const LEFT = 150;
const RIGHT = 190;
const ROW_H = 26;
const ROW_GAP = 8;
const AXIS_H = 22;

const params = new URLSearchParams(location.search);
let start = params.get("start") || new Date().toLocaleDateString("sv-SE");
let data = null;
const box = document.getElementById("week");
const tooltip = document.getElementById("tooltip");

function shiftWeek(n) {
  const d = new Date(`${data ? data.monday : start}T12:00:00`);
  d.setDate(d.getDate() + 7 * n);
  start = d.toLocaleDateString("sv-SE");
  load();
}

async function load() {
  setLoadStatus("Cargando…");
  let body;
  try {
    ({ body } = await api(`/api/week?start=${start}`));
  } catch (e) {
    setLoadStatus(`No se pudo cargar la semana: ${e.message}`, true);
    return;
  }
  setLoadStatus("");
  data = body;
  history.replaceState(null, "", `/week?start=${data.monday}`);
  render();
}

function weekColors() {
  const totals = new Map();
  for (const d of data.days) for (const [app, ms] of d.app_totals) totals.set(app, (totals.get(app) || 0) + ms);
  const ranked = [...totals.entries()].sort((a, b) => b[1] - a[1]).map(([a]) => a);
  return { colors: rankColors(ranked), ranked, totals };
}

/** Hours with at least 10 minutes of activity over the week (ignores stray blips). */
function hourRange() {
  const perHour = new Array(24).fill(0);
  for (const d of data.days) {
    for (const [idx, key] of d.bins) {
      if (key in STATE_KEYS) continue;
      // Use local clock hour so 25-hour DST fall-back days never overflow perHour[24].
      const h = new Date(d.start + idx * data.bin_ms).getHours();
      if (h >= 0 && h < 24) perHour[h] += data.bin_ms;
    }
  }
  const busy = perHour.map((ms, h) => (ms >= 10 * 60000 ? h : null)).filter((h) => h !== null);
  if (!busy.length) return [7, 20];
  return [busy[0], Math.min(24, busy[busy.length - 1] + 1)];
}

function render() {
  const { colors, ranked, totals } = weekColors();
  const monday = new Date(`${data.monday}T12:00:00`);
  const sunday = new Date(monday);
  sunday.setDate(sunday.getDate() + 6);
  const fmt = (d) => d.toLocaleDateString("es-ES", { day: "numeric", month: "short" });
  document.getElementById("week-label").textContent = `Semana del ${fmt(monday)} al ${fmt(sunday)}`;

  const summary = document.getElementById("summary");
  summary.replaceChildren();
  const activeMs = data.days.reduce((s, d) => s + d.active_ms, 0);
  const meetings = data.days.flatMap((d) => d.meetings);
  const meetMs = meetings.reduce((s, m) => s + (m.end - m.start), 0);
  summary.append(el("span", { class: "chip strong" }, `Activo ${duration(activeMs)}`));
  if (meetings.length) {
    const dot = el("span", { class: "dot" });
    dot.style.background = cssVar("--audio");
    summary.append(el("span", { class: "chip" }, dot, `${meetings.length} reunión${meetings.length === 1 ? "" : "es"} · ${duration(meetMs)}`));
  }
  for (const app of ranked.slice(0, TOP_APPS)) {
    const dot = el("span", { class: "dot" });
    dot.style.background = appColor(app, colors);
    summary.append(el("span", { class: "chip" }, dot, `${prettyApp(app)} ${duration(totals.get(app))}`));
  }

  const [h0, h1] = hourRange();
  const width = Math.max(720, box.clientWidth - 24);
  const plotW = width - LEFT - RIGHT;
  const hour = 3600000;
  const x = (dayStart, ts) => LEFT + ((ts - dayStart - h0 * hour) / ((h1 - h0) * hour)) * plotW;
  const height = AXIS_H + data.days.length * (ROW_H + ROW_GAP);
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height });
  const tips = [];

  const axis = svgEl("g", { class: "axis" });
  for (let h = h0; h <= h1; h++) {
    const px = LEFT + ((h - h0) / (h1 - h0)) * plotW;
    axis.append(svgEl("line", { x1: px, x2: px, y1: AXIS_H - 4, y2: height }));
    const t = svgEl("text", { x: px + 3, y: 12 });
    t.textContent = `${String(h).padStart(2, "0")}:00`;
    axis.append(t);
  }
  svg.append(axis);

  data.days.forEach((d, i) => {
    const y = AXIS_H + i * (ROW_H + ROW_GAP);
    const row = svgEl("g", { class: "week-row" });
    row.addEventListener("click", () => { location.href = `/day?date=${d.date}`; });
    const label = svgEl("text", { x: 0, y: y + ROW_H / 2 + 4, class: "lane-label" });
    const day = new Date(`${d.date}T12:00:00`);
    label.textContent = `${DAY_NAMES[i]} ${day.getDate()}`;
    row.append(label);
    row.append(svgEl("rect", { x: LEFT, y, width: plotW, height: ROW_H, class: "lane-bg" }));
    for (const [idx, key] of d.bins) {
      const t1 = d.start + idx * data.bin_ms;
      const x1 = x(d.start, t1);
      const x2 = x(d.start, t1 + data.bin_ms);
      if (x2 < LEFT || x1 > LEFT + plotW) continue;
      const isState = key in STATE_KEYS;
      if (isState && !STATE_KEYS[key]) continue;
      const fill = isState ? cssVar(STATE_KEYS[key]) : appColor(key, colors);
      const r = svgEl("rect", { x: Math.max(LEFT, x1), y: y + 4, width: Math.max(0.6, Math.min(x2, LEFT + plotW) - Math.max(LEFT, x1)), height: ROW_H - 8, fill });
      r.setAttribute("data-tip", tips.length);
      tips.push(`${hhmm(t1)} · ${isState ? STATE_NAMES[key] || key : prettyApp(key)}`);
      row.append(r);
    }
    for (const m of d.meetings) {
      const x1 = Math.max(LEFT, x(d.start, m.start));
      const x2 = Math.min(LEFT + plotW, x(d.start, m.end));
      if (x2 <= x1) continue;
      const r = svgEl("rect", { x: x1, y: y + 1, width: Math.max(2, x2 - x1), height: ROW_H - 2, class: "week-meeting", rx: 3 });
      r.setAttribute("data-tip", tips.length);
      tips.push(`📞 ${m.app} · ${hhmm(m.start)}–${hhmm(m.end)} (${duration(m.end - m.start)})`);
      row.append(r);
    }
    const info = svgEl("text", { x: LEFT + plotW + 10, y: y + ROW_H / 2 + 4, class: "week-info" });
    const meetN = d.meetings.length;
    info.textContent = d.active_ms
      ? `${duration(d.active_ms)} activo${meetN ? ` · ${meetN} reun.` : ""}`
      : "—";
    row.append(info);
    svg.append(row);
  });

  svg.addEventListener("mousemove", (ev) => {
    const id = ev.target.getAttribute && ev.target.getAttribute("data-tip");
    if (id === null || tips[id] === undefined) { tooltip.hidden = true; return; }
    tooltip.textContent = tips[id];
    tooltip.hidden = false;
    const pad = 14;
    const w = tooltip.offsetWidth;
    const h = tooltip.offsetHeight;
    let left = ev.clientX + pad;
    let top = ev.clientY + pad;
    if (left + w > window.innerWidth - 8) left = ev.clientX - w - pad;
    if (top + h > window.innerHeight - 8) top = ev.clientY - h - pad;
    tooltip.style.left = `${Math.max(4, left)}px`;
    tooltip.style.top = `${Math.max(4, top)}px`;
  });
  svg.addEventListener("mouseleave", () => { tooltip.hidden = true; });
  box.replaceChildren(svg);
}

document.getElementById("prev").addEventListener("click", () => shiftWeek(-1));
document.getElementById("next").addEventListener("click", () => shiftWeek(1));
document.getElementById("this-week").addEventListener("click", () => {
  start = new Date().toLocaleDateString("sv-SE");
  load();
});
document.addEventListener("keydown", (ev) => {
  if (ev.target.closest("input, select, textarea")) return;
  if (ev.key === "ArrowLeft") shiftWeek(-1);
  else if (ev.key === "ArrowRight") shiftWeek(1);
});
window.addEventListener("resize", () => data && render());
load();
