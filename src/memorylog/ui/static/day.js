"use strict";

// --- constants ----------------------------------------------------------------

const STATE_LABELS = {
  idle: "Inactivo", locked: "Bloqueado", paused: "En pausa", excluded: "Actividad excluida", gap: "Sin datos",
};
const LEFT = 128;          // label column
const AXIS_H = 22;
const ROW_H = 18;
const ROW_GAP = 5;
const FOCUS_BIN = 5 * 60000;
// A 5-minute slice counts as "Foco" with few window changes and one main app.
const FOCUS_MAX_SWITCHES = 6;
const FOCUS_MIN_SHARE = 0.6;
const PAUSE_SPLIT = 2 * 60000;  // idle/locked longer than this splits work blocks
const FOCUS = {
  focus: { label: "Foco", color: () => cssVar("--accent") },
  switching: { label: "Cambios frecuentes", color: () => "#e0a030" },
  meeting: { label: "Reunión", color: () => cssVar("--audio") },
  excluded: { label: "Excluida", color: () => cssVar("--excluded") },
  idle: { label: "Inactivo", color: () => cssVar("--idle") },
  locked: { label: "Bloqueado", color: () => cssVar("--locked") },
  paused: { label: "En pausa", color: () => cssVar("--paused") },
};

const params = new URLSearchParams(location.search);
const initialTab = params.get("tab");
const state = {
  date: params.get("date") || new Date().toLocaleDateString("sv-SE"),
  focusTs: params.get("ts") ? Number(params.get("ts")) : null,
  list: initialTab === "audio" ? "audio" : "blocks",
  range: "workday",
  data: null,
  view: null,
  cursor: null,
  derived: null,
  detail: null,
};

const chart = document.getElementById("chart");
const hoursBox = document.getElementById("hours");
const tooltip = document.getElementById("tooltip");
const dateInput = document.getElementById("date");

// --- data -----------------------------------------------------------------------

function overlap(a1, a2, b1, b2) {
  return Math.max(0, Math.min(a2, b2) - Math.max(a1, b1));
}

function derive(data) {
  const ranked = data.app_totals.map(([app]) => app);
  const colors = rankColors(ranked);
  const top = ranked.slice(0, TOP_APPS);
  const active = data.blocks.filter((b) => b.state === "active");
  const hasOthers = active.some((b) => !colors.has(b.process));
  const shots = data.shots.slice().sort((a, b) => a.ts - b.ts);
  const end = Math.min(data.end, data.now);
  return {
    colors, top, hasOthers, shots,
    totals: new Map(data.app_totals),
    workday: workdayBounds(data),
    focus: focusSegments(data, end),
    groups: workGroups(data),
  };
}

function workdayBounds(data) {
  const active = data.blocks.filter((b) => b.state === "active");
  const starts = active.map((b) => b.start).concat(data.meetings.map((m) => m.start), data.audio.map((a) => a.start));
  const ends = active.map((b) => b.end).concat(data.meetings.map((m) => m.end), data.audio.map((a) => a.end));
  if (!starts.length) return [data.start, data.end];
  const pad = 10 * 60000;
  return [Math.max(data.start, Math.min(...starts) - pad), Math.min(data.end, Math.max(...ends) + pad)];
}

/** "Foco" lane: per 5-minute bin, what dominated. */
function focusSegments(data, end) {
  const segs = [];
  for (let t = data.start; t < end; t += FOCUS_BIN) {
    const t2 = Math.min(t + FOCUS_BIN, end);
    const len = t2 - t;
    let meeting = 0;
    for (const m of data.meetings) meeting += overlap(t, t2, m.start, m.end);
    const byState = {};
    const byApp = {};
    let switches = 0;
    for (const b of data.blocks) {
      const o = overlap(t, t2, b.start, b.end);
      if (!o) continue;
      if (b.state === "active") {
        byApp[b.process] = (byApp[b.process] || 0) + o;
        if (b.start >= t && b.start < t2) switches++;
      } else {
        byState[b.state] = (byState[b.state] || 0) + o;
      }
    }
    const activeMs = Object.values(byApp).reduce((s, v) => s + v, 0);
    let cls = null;
    if (meeting >= len / 2) cls = "meeting";
    else {
      const [st, stMs] = Object.entries(byState).sort((a, b) => b[1] - a[1])[0] || [null, 0];
      if (st && st !== "gap" && stMs >= len / 2) cls = st in FOCUS ? st : null;
      else if (activeMs >= len / 5) {
        const dominant = Math.max(...Object.values(byApp));
        cls = switches <= FOCUS_MAX_SWITCHES && dominant >= activeMs * FOCUS_MIN_SHARE ? "focus" : "switching";
      }
    }
    const prev = segs[segs.length - 1];
    if (cls && prev && prev.cls === cls && prev.end === t) prev.end = t2;
    else if (cls) segs.push({ cls, start: t, end: t2 });
  }
  return segs;
}

/** Work blocks: activity between pauses (idle/locked/paused >= 2 min). */
function workGroups(data) {
  const out = [];
  let cur = null;
  const close = () => { if (cur) out.push(cur); cur = null; };
  for (const b of data.blocks) {
    const dur = b.end - b.start;
    const isPause = ["idle", "locked", "paused", "gap"].includes(b.state);
    if (isPause && dur >= PAUSE_SPLIT) {
      close();
      const prev = out[out.length - 1];
      if (prev && prev.type === "pause" && prev.state === b.state) prev.end = b.end;
      else out.push({ type: "pause", state: b.state, start: b.start, end: b.end });
      continue;
    }
    if (!cur) cur = { type: "work", start: b.start, end: b.end, apps: {}, titles: {}, blocks: [] };
    cur.end = Math.max(cur.end, b.end);
    cur.blocks.push(b);
    if (b.state === "active") {
      cur.apps[b.process] = (cur.apps[b.process] || 0) + dur;
      for (const t of b.titles) cur.titles[t] = (cur.titles[t] || 0) + dur / Math.max(1, b.titles.length);
    } else if (b.state === "excluded") {
      cur.apps["[excluida]"] = (cur.apps["[excluida]"] || 0) + dur;
    }
  }
  close();
  for (const m of data.meetings) {
    out.push({ type: "meeting", id: m.id, start: m.start, end: m.end, app: m.app, service: m.service, title: m.title });
  }
  return out.sort((a, b) => a.start - b.start || (a.type === "meeting" ? -1 : 1));
}

// --- loading & navigation -------------------------------------------------------

function saveUrl() {
  const p = new URLSearchParams({ date: state.date });
  if (state.cursor) p.set("ts", state.cursor);
  if (state.list === "audio") p.set("tab", "audio");
  history.replaceState(null, "", `/day?${p}`);
}

function navigateDate(newDate) {
  state.date = newDate;
  state.view = null;
  state.cursor = null;
  document.getElementById("detail").hidden = true;
  saveUrl();
  load();
}

function shiftDate(days) {
  const d = new Date(`${state.date}T12:00:00`);
  d.setDate(d.getDate() + days);
  navigateDate(d.toLocaleDateString("sv-SE"));
}

async function load(background = false) {
  dateInput.value = state.date;
  if (!background) setLoadStatus("Cargando…");
  let body;
  try {
    ({ body } = await api(`/api/day?date=${state.date}`, { background }));
  } catch (e) {
    // A failed background refresh keeps the current view; a user-driven load says why.
    if (!background || !state.data) setLoadStatus(`No se pudo cargar el día: ${e.message}`, true);
    return;
  }
  setLoadStatus("");
  state.data = body;
  state.derived = derive(body);
  if (!state.view) {
    setRange(state.range, false);
    if (state.focusTs) {
      const d = body;
      state.view = [Math.max(d.start, state.focusTs - 30 * 60000), Math.min(d.end, state.focusTs + 30 * 60000)];
      state.range = null;
      showDetail(state.focusTs);
      state.focusTs = null;
    }
  } else if (background && (state.range === "workday" || state.range === "lasthour")) {
    // Extend the visible right edge when today auto-refreshes in dynamic range modes.
    setRange(state.range, false);
  }
  render();
}

function setRange(name, redraw = true) {
  const d = state.data;
  const [ws, we] = state.derived.workday;
  const noon = new Date(`${state.date}T14:00:00`).getTime();
  const now = Math.min(d.now, d.end);
  const ranges = {
    workday: [ws, we],
    morning: [ws, Math.max(ws + 3600000, Math.min(noon, we))],
    afternoon: [Math.min(noon, we - 3600000), we],
    lasthour: [Math.max(d.start, (now < d.end ? now : we) - 3600000), now < d.end ? now : we],
    full: [d.start, d.end],
  };
  state.range = name;
  state.view = ranges[name] || ranges.workday;
  if (redraw) render();
}

// --- chart ------------------------------------------------------------------------

let tips = [];
let lastTipId = null;
let lastTipPos = { x: 0, y: 0 };
let chartMeta = null;

function addTip(node, info) {
  node.setAttribute("data-tip", tips.length);
  tips.push(info);
  return node;
}

function updateCursorLine() {
  if (!chartMeta) return;
  const { svg, x, vs, ve, height } = chartMeta;
  const existing = svg.querySelector("line.cursor");
  if (state.cursor && state.cursor >= vs && state.cursor <= ve) {
    const cx = x(state.cursor);
    if (existing) {
      existing.setAttribute("x1", cx);
      existing.setAttribute("x2", cx);
    } else {
      svg.append(svgEl("line", { x1: cx, x2: cx, y1: AXIS_H - 4, y2: height, class: "cursor" }));
    }
  } else if (existing) {
    existing.remove();
  }
}

function tickStep(spanMs) {
  for (const m of [5, 10, 15, 30, 60, 120, 180, 240]) if (spanMs / (m * 60000) <= 14) return m * 60000;
  return 360 * 60000;
}

function render() {
  const { data, derived } = state;
  if (!data) return;
  document.querySelectorAll("[data-range]").forEach((b) => b.classList.toggle("active", b.dataset.range === state.range));
  document.querySelectorAll("[data-list]").forEach((b) => b.classList.toggle("active", b.dataset.list === state.list));
  const [vs, ve] = state.view;
  document.getElementById("range").textContent = `${hhmm(vs)} – ${hhmm(ve)} (${duration(ve - vs)})`;
  tips = [];
  lastTipId = null;
  renderSummary();
  renderChart(vs, ve);
  renderHours(vs, ve);
  renderList(vs, ve);
}

function scales(vs, ve) {
  const width = Math.max(640, chart.clientWidth - 24);
  const x = (ts) => LEFT + ((ts - vs) / (ve - vs)) * (width - LEFT - 8);
  const tsAt = (px) => vs + ((px - LEFT) / (width - LEFT - 8)) * (ve - vs);
  return { width, x, tsAt };
}

function renderChart(vs, ve) {
  const { data, derived } = state;
  const { width, x, tsAt } = scales(vs, ve);
  const rows = [{ kind: "focus", label: "Foco" }, { kind: "meetings", label: "Reuniones" }];
  for (const app of derived.top) rows.push({ kind: "app", app, label: prettyApp(app) });
  if (derived.hasOthers) rows.push({ kind: "others", label: "Otras" });
  rows.push({ kind: "audio", label: "Audio" }, { kind: "shots", label: "Capturas", h: 8 });
  let y = AXIS_H;
  for (const r of rows) { r.y = y; r.h = r.h || ROW_H; y += r.h + ROW_GAP; }
  const height = y + 2;
  const rowOf = (app) => rows.find((r) => r.kind === "app" && r.app === app) || rows.find((r) => r.kind === "others");
  const clipX = (t1, t2) => {
    const a = x(Math.max(t1, vs));
    return [a, Math.max(1, x(Math.min(t2, ve)) - a)];
  };
  const visible = (t1, t2) => t2 > vs && t1 < ve;

  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height });

  // meeting bands behind everything
  for (const m of data.meetings) {
    if (!visible(m.start, m.end)) continue;
    const [mx, mw] = clipX(m.start, m.end);
    svg.append(svgEl("rect", { x: mx, y: AXIS_H - 2, width: mw, height: height - AXIS_H, class: "meeting-band" }));
  }
  // axis
  const axis = svgEl("g", { class: "axis" });
  const step = tickStep(ve - vs);
  for (let t = Math.ceil(vs / step) * step; t <= ve; t += step) {
    const px = x(t);
    axis.append(svgEl("line", { x1: px, x2: px, y1: AXIS_H - 4, y2: height }));
    const label = svgEl("text", { x: px + 3, y: 12 });
    label.textContent = hhmm(t);
    axis.append(label);
  }
  svg.append(axis);

  for (const r of rows) {
    const label = svgEl("text", { x: 0, y: r.y + r.h / 2 + 4, class: "lane-label" });
    let text = r.label;
    if (r.kind === "app") text += ` · ${duration(derived.totals.get(r.app) || 0)}`;
    label.textContent = text.length > 20 ? text.slice(0, 19) + "…" : text;
    svg.append(label);
    svg.append(svgEl("rect", { x: LEFT, y: r.y, width: width - LEFT - 8, height: r.h, class: "lane-bg" }));
  }

  const focusRow = rows[0];
  for (const s of derived.focus) {
    if (!visible(s.start, s.end)) continue;
    const [sx, sw] = clipX(s.start, s.end);
    svg.append(addTip(svgEl("rect", { x: sx, y: focusRow.y, width: sw, height: focusRow.h, fill: FOCUS[s.cls].color(), rx: 2 }),
      { title: FOCUS[s.cls].label, start: s.start, end: s.end }));
  }

  const meetRow = rows[1];
  for (const m of data.meetings) {
    if (!visible(m.start, m.end)) continue;
    const [mx, mw] = clipX(m.start, m.end);
    svg.append(addTip(svgEl("rect", { x: mx, y: meetRow.y, width: mw, height: meetRow.h, rx: 3, class: "meeting" }),
      { title: `📞 Reunión (${m.app})`, start: m.start, end: m.end }));
    if (mw > 70) {
      const t = svgEl("text", { x: mx + 4, y: meetRow.y + meetRow.h - 5, class: "bar-label" });
      t.textContent = `${m.app} · ${duration(m.end - m.start)}`;
      svg.append(t);
    }
  }

  for (const b of data.blocks) {
    if (b.state !== "active" || !visible(b.start, b.end)) continue;
    const r = rowOf(b.process);
    if (!r) continue;
    const [bx, bw] = clipX(b.start, b.end);
    svg.append(addTip(svgEl("rect", { x: bx, y: r.y, width: bw, height: r.h, fill: appColor(b.process, derived.colors), class: "block" }),
      { title: prettyApp(b.process), sub: b.titles.join(" | "), start: b.start, end: b.end, shot: true }));
  }

  const audioRow = rows.find((r) => r.kind === "audio");
  for (const s of data.audio) {
    if (!visible(s.start, s.end)) continue;
    const [ax, aw] = clipX(s.start, s.end);
    const text = s.text.length > 220 ? s.text.slice(0, 219) + "…" : s.text;
    svg.append(addTip(svgEl("rect", { x: ax, y: audioRow.y, width: Math.max(2, aw), height: audioRow.h, rx: 3, class: "audio" }),
      { title: `♪ ${s.who}${s.language ? ` (${s.language})` : ""}`, sub: text, start: s.start, end: s.end }));
  }

  const shotRow = rows[rows.length - 1];
  for (const s of derived.shots) {
    if (s.ts < vs || s.ts > ve) continue;
    const px = x(s.ts);
    const hasOcr = s.has_ocr || s.ocr === "done" || s.ocr === "same";
    svg.append(svgEl("line", { x1: px, x2: px, y1: shotRow.y, y2: shotRow.y + shotRow.h, class: `shot${hasOcr ? " ocr" : ""}` }));
  }

  chartMeta = { svg, x, vs, ve, height };
  updateCursorLine();
  attachInteractions(svg, tsAt, height);
  chart.replaceChildren(svg);
}

/** F: minutes per app in each hour, aligned with the chart's time axis. */
function renderHours(vs, ve) {
  const { data, derived } = state;
  const { width, x } = scales(vs, ve);
  const H = 64;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${H + 18}`, height: H + 18 });
  const label = svgEl("text", { x: 0, y: H / 2, class: "lane-label" });
  label.textContent = "Por horas";
  svg.append(label);
  const hour = 3600000;
  const first = Math.floor(vs / hour) * hour;
  for (let h = first; h < ve; h += hour) {
    const h2 = h + hour;
    const per = new Map();
    for (const b of data.blocks) {
      if (b.state !== "active") continue;
      const o = overlap(h, h2, b.start, b.end);
      if (!o) continue;
      const key = derived.colors.has(b.process) ? b.process : "Otras";
      per.set(key, (per.get(key) || 0) + o);
    }
    const x1 = x(Math.max(h, vs)) + 2;
    const x2 = x(Math.min(h2, ve)) - 2;
    if (x2 - x1 < 3) continue;
    let yTop = H;
    const parts = [...per.entries()].sort((a, b) => b[1] - a[1]);
    const total = parts.reduce((s, [, v]) => s + v, 0);
    for (const [app, ms] of parts) {
      const hgt = (ms / hour) * H;
      yTop -= hgt;
      svg.append(svgEl("rect", { x: x1, y: yTop, width: x2 - x1, height: Math.max(0.5, hgt), fill: app === "Otras" ? OTHER_COLOR : appColor(app, derived.colors) }));
    }
    const hit = svgEl("rect", { x: x1, y: 0, width: x2 - x1, height: H, class: "hit" });
    addTip(hit, { title: `${hhmm(h)}–${hhmm(h2)} · activo ${duration(total)}`,
      sub: parts.map(([a, ms]) => `${a === "Otras" ? a : prettyApp(a)} ${duration(ms)}`).join(" · ") });
    svg.append(hit);
    const t = svgEl("text", { x: (x1 + x2) / 2, y: H + 14, class: "hour-label" });
    t.textContent = new Date(h).getHours();
    svg.append(t);
  }
  svg.addEventListener("mousemove", onTipMove);
  svg.addEventListener("mouseleave", hideTip);
  hoursBox.replaceChildren(svg);
}

// --- interactions (G) -----------------------------------------------------------

function nearestShot(t1, t2) {
  const shots = state.derived.shots;
  if (!shots.length) return null;
  // Binary search for the first screenshot at or after t1.
  let lo = 0;
  let hi = shots.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (shots[mid].ts < t1) lo = mid + 1;
    else hi = mid;
  }
  if (lo >= shots.length || shots[lo].ts > t2) return null;
  // Binary search for the screenshot closest to the midpoint within [t1, t2].
  const target = (t1 + t2) / 2;
  let left = lo;
  let right = shots.length - 1;
  while (left < right) {
    const mid = (left + right) >> 1;
    if (shots[mid].ts < target) left = mid + 1;
    else right = mid;
  }
  const cand = shots[left].ts <= t2 ? shots[left] : null;
  const prev = left > lo ? shots[left - 1] : null;
  if (!cand) return prev;
  if (!prev) return cand;
  return Math.abs(prev.ts - target) <= Math.abs(cand.ts - target) ? prev : cand;
}

function positionTip(clientX, clientY) {
  const pad = 14;
  const w = tooltip.offsetWidth;
  const h = tooltip.offsetHeight;
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + w > window.innerWidth - 8) left = clientX - w - pad;
  if (top + h > window.innerHeight - 8) top = clientY - h - pad;
  tooltip.style.left = `${Math.max(4, left)}px`;
  tooltip.style.top = `${Math.max(4, top)}px`;
}

function onTipMove(ev) {
  const id = ev.target.getAttribute && ev.target.getAttribute("data-tip");
  if (id === null || id === undefined || tips[id] === undefined) return hideTip();
  lastTipPos = { x: ev.clientX, y: ev.clientY };
  if (id !== lastTipId) {
    lastTipId = id;
    const info = tips[id];
    const children = [el("strong", { text: info.title })];
    if (info.start !== undefined) {
      children.push(el("div", { class: "muted", text: `${hhmm(info.start)}–${hhmm(info.end)} · ${duration(info.end - info.start)}` }));
    }
    if (info.sub) children.push(el("div", { class: "tip-sub", text: info.sub.length > 300 ? info.sub.slice(0, 299) + "…" : info.sub }));
    if (info.shot) {
      const s = nearestShot(info.start, info.end);
      if (s) {
        const img = el("img", { src: `/shot/${s.id}`, alt: "", class: "tip-img" });
        img.addEventListener("load", () => {
          if (!tooltip.hidden && lastTipId === id) positionTip(lastTipPos.x, lastTipPos.y);
        });
        children.push(img);
      }
    }
    tooltip.replaceChildren(...children);
  }
  tooltip.hidden = false;
  positionTip(ev.clientX, ev.clientY);
}

function hideTip() {
  lastTipId = null;
  tooltip.hidden = true;
}

function zoomAround(center, factor) {
  const { data } = state;
  const [vs, ve] = state.view;
  const span = Math.min(data.end - data.start, Math.max(5 * 60000, (ve - vs) * factor));
  let s = center - (center - vs) * (span / (ve - vs));
  s = Math.max(data.start, Math.min(s, data.end - span));
  state.view = [s, s + span];
  state.range = null;
  render();
}

function attachInteractions(svg, tsAt, height) {
  let startX = null;
  let sel = null;
  const pos = (ev) => {
    const r = svg.getBoundingClientRect();
    return ((ev.clientX - r.left) / r.width) * svg.viewBox.baseVal.width;
  };
  svg.addEventListener("mousedown", (ev) => {
    startX = pos(ev);
    sel = svgEl("rect", { x: startX, y: 0, width: 0, height, class: "selection" });
    svg.append(sel);
    hideTip();
  });
  svg.addEventListener("mousemove", (ev) => {
    if (startX === null) return onTipMove(ev);
    const px = pos(ev);
    sel.setAttribute("x", Math.min(px, startX));
    sel.setAttribute("width", Math.abs(px - startX));
  });
  svg.addEventListener("mouseup", (ev) => {
    if (startX === null) return;
    const px = pos(ev);
    const [a, b] = [Math.min(px, startX), Math.max(px, startX)];
    startX = null;
    if (b - a > 6) {
      const t1 = Math.max(state.data.start, tsAt(a));
      const t2 = Math.min(state.data.end, tsAt(b));
      if (t2 - t1 >= 60000) { state.view = [t1, t2]; state.range = null; }
      render();
    } else if (a >= LEFT) {
      showDetail(Math.round(tsAt(a)));
    } else {
      render();
    }
  });
  svg.addEventListener("mouseleave", () => {
    hideTip();
    if (startX !== null) { startX = null; render(); }
  });
  svg.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    zoomAround(tsAt(pos(ev)), ev.deltaY > 0 ? 1.25 : 0.8);
  }, { passive: false });
}

// --- summary & lists ------------------------------------------------------------

function renderSummary() {
  const { data, derived } = state;
  const box = document.getElementById("summary");
  box.replaceChildren();
  const st = data.state_totals;
  const meetMs = data.meetings.reduce((s, m) => s + (m.end - m.start), 0);
  box.append(el("span", { class: "chip strong" }, `Activo ${duration(st.active || 0)}`));
  if (data.meetings.length) {
    const dot = el("span", { class: "dot" });
    dot.style.background = cssVar("--audio");
    box.append(el("span", { class: "chip" }, dot, `${data.meetings.length} reunión${data.meetings.length > 1 ? "es" : ""} · ${duration(meetMs)}`));
  }
  for (const app of derived.top) {
    const dot = el("span", { class: "dot" });
    dot.style.background = appColor(app, derived.colors);
    box.append(el("span", { class: "chip" }, dot, `${prettyApp(app)} ${duration(derived.totals.get(app))}`));
  }
  for (const key of ["idle", "locked", "paused", "excluded"]) {
    if (!st[key]) continue;
    const dot = el("span", { class: "dot" });
    dot.style.background = cssVar(`--${key}`);
    box.append(el("span", { class: "chip muted" }, dot, `${STATE_LABELS[key]} ${duration(st[key])}`));
  }
}

function topEntries(obj, n) {
  return Object.entries(obj).sort((a, b) => b[1] - a[1]).slice(0, n);
}

function renderList(vs, ve) {
  const box = document.getElementById("list");
  box.replaceChildren();
  if (state.list === "audio") return renderTranscript(box, vs, ve);
  const groups = state.derived.groups.filter((g) => g.end > vs && g.start < ve);
  if (!groups.length) box.append(el("p", { class: "muted", text: "Sin actividad en este tramo." }));
  for (const g of groups) {
    const time = `${hhmm(g.start)}–${hhmm(g.end)}`;
    const dur = duration(g.end - g.start);
    if (g.type === "pause") {
      box.append(el("div", { class: "group pause" },
        el("span", { class: "time", text: time }), el("span", { class: "dur", text: dur }),
        el("span", { class: "muted", text: STATE_LABELS[g.state] || g.state })));
      continue;
    }
    if (g.type === "meeting") {
      const mLabel = g.title ? `${g.title} (${g.service || g.app})` : `Reunión (${g.service || g.app})`;
      const openLink = g.id
        ? el("a", {
            href: `/meetings?id=${g.id}`,
            class: "meeting-open-link",
            text: "Ver reunión →",
            onclick: (ev) => ev.stopPropagation(),
          })
        : null;
      box.append(el("div", { class: "group meeting-row", onclick: () => showDetail(Math.round((g.start + g.end) / 2)) },
        el("span", { class: "time", text: time }), el("span", { class: "dur", text: dur }),
        el("span", { text: `📞 ${mLabel}` }),
        openLink));
      continue;
    }
    const apps = topEntries(g.apps, 3);
    const titles = topEntries(g.titles, 3).map(([t]) => (t.length > 70 ? t.slice(0, 69) + "…" : t));
    const label = el("span", { class: "apps" }, apps.map(([app]) => {
      const dot = el("span", { class: "dot" });
      dot.style.background = app === "[excluida]" ? cssVar("--excluded") : appColor(app, state.derived.colors);
      return el("span", { class: "app" }, dot, app === "[excluida]" ? "Excluida" : prettyApp(app));
    }));
    const summary = el("summary", {},
      el("span", { class: "time", text: time }), el("span", { class: "dur", text: dur }),
      label, el("span", { class: "titles muted", text: titles.join(" · ") }));
    const inner = el("table", {}, el("tbody", {}, g.blocks.filter((b) => b.state !== "gap").map((b) =>
      el("tr", { class: "clickable", onclick: () => showDetail(Math.round((b.start + b.end) / 2)) },
        el("td", { class: "time", text: `${hhmm(b.start)}–${hhmm(b.end)}` }),
        el("td", { class: "time", text: duration(b.end - b.start) }),
        el("td", { text: b.state === "active" ? prettyApp(b.process) : STATE_LABELS[b.state] }),
        el("td", { text: b.titles.join(" | ") })))));
    box.append(el("details", { class: "group work" }, summary, inner));
  }
}

function formatAudioWho(s) {
  if (s.speaker_name && s.process) return `${s.speaker_name} (${prettyApp(s.process)})`;
  return s.who;
}

function renderTranscript(box, vs, ve) {
  const spans = state.data.audio.filter((s) => s.end >= vs && s.start <= ve);
  if (!spans.length) box.append(el("p", { class: "muted", text: "Sin audio transcrito en este tramo." }));
  box.append(el("table", { class: "transcript" }, el("tbody", {}, spans.map((s) => {
    const canTag = s.source !== "mic" && (s.has_embedding || s.speaker_id) && s.segment_ids && s.segment_ids.length;
    const tagBtn = canTag
      ? el("button", {
          type: "button",
          class: "tag-btn",
          title: "Identificar voz",
          text: s.speaker_name ? "✎" : "Etiquetar voz",
          onclick: (ev) => {
            ev.stopPropagation();
            openSpeakerPicker({
              segmentIds: s.segment_ids,
              currentSpeaker: s.speaker_name,
              currentSpeakerId: s.speaker_id,
              reidentifyAllDefault: true,
              onSaved: () => load(true),
            });
          },
        })
      : null;
    return el("tr", { class: "clickable", onclick: () => showDetail(s.start) },
      el("td", { class: "time" },
        el("div", { text: hhmmss(s.start) }),
        el("div", { text: `${formatAudioWho(s)}${s.language ? ` (${s.language})` : ""}` }),
        makeClipButton(s.clip_id),
        tagBtn,
      ),
      el("td", {}, el("p", { text: s.text })));
  }))));
}

// --- detail ---------------------------------------------------------------------

function renderQuickExclusions(session) {
  const actions = document.getElementById("detail-actions");
  if (!actions) return;
  actions.replaceChildren();
  if (!session || session.state !== "active" || !session.process) {
    actions.hidden = true;
    return;
  }
  const proc = session.process;
  const feedback = el("span", { class: "action-feedback", role: "status" });

  function makeBtn(label, mode) {
    const btn = el("button", { type: "button", class: "btn-subtle", text: label });
    btn.addEventListener("click", async () => {
      const question =
        mode === "full"
          ? `¿Excluir «${prettyApp(proc)}» por completo? A partir de ahora no se guardará ` +
            "su título, ni capturas, ni su audio. Se puede deshacer en Configuración."
          : `¿Dejar de hacer capturas de «${prettyApp(proc)}»? Se puede deshacer en Configuración.`;
      if (!window.confirm(question)) return;
      btn.disabled = true;
      feedback.textContent = "Guardando…";
      feedback.className = "action-feedback muted";
      try {
        const { status, body } = await api("/api/exclusions/quick", {
          method: "POST",
          body: JSON.stringify({ process: proc, mode }),
        });
        if (status === 200 && body.ok) {
          feedback.textContent = body.added
            ? `«${prettyApp(proc)}» añadido a exclusiones; el colector lo aplicará en ~10 s.`
            : `«${prettyApp(proc)}» ya estaba en esa lista de exclusiones.`;
          feedback.className = "action-feedback ok";
        } else {
          btn.disabled = false;
          feedback.textContent = body.detail || "No se pudo guardar.";
          feedback.className = "action-feedback fail";
        }
      } catch (e) {
        btn.disabled = false;
        feedback.textContent = e.message || "Error al guardar.";
        feedback.className = "action-feedback fail";
      }
    });
    return btn;
  }

  actions.append(
    el("span", { class: "muted", text: `Privacidad (${prettyApp(proc)}):` }),
    makeBtn("Sin capturas para esta app", "screen"),
    makeBtn("Excluir app", "full"),
    feedback
  );
  actions.hidden = false;
}

const lightboxEl = document.getElementById("lightbox");

function renderLightbox(shot) {
  if (!shot || !shot.url) {
    lightboxEl.hidden = true;
    return;
  }
  const img = document.getElementById("lb-img");
  img.setAttribute("src", shot.url);
  img.setAttribute("alt", `Captura de las ${shot.time}`);
  document.getElementById("lb-caption").textContent = `${shot.time} · monitor ${shot.monitor}`;
  document.getElementById("lb-prev").disabled = !shot.prev_id;
  document.getElementById("lb-next").disabled = !shot.next_id;
  const monBox = document.getElementById("lb-monitors");
  monBox.replaceChildren();
  const mons = shot.monitors || [];
  if (mons.length > 1) {
    for (const m of mons) {
      monBox.append(el("button", {
        type: "button",
        class: `btn-subtle${m.id === shot.id ? " active" : ""}`,
        text: `Monitor ${m.monitor}`,
        onclick: () => showDetail(m.ts, m.id),
      }));
    }
  }
}

function openLightbox() {
  const shot = state.detail?.shot;
  if (!shot || !shot.url) return;
  renderLightbox(shot);
  lightboxEl.hidden = false;
}

function closeLightbox() {
  lightboxEl.hidden = true;
}

function buildDetailMarkdown(detail) {
  const s = detail.session;
  const win = !s
    ? "Sin datos de ventana"
    : s.state === "active"
      ? `${prettyApp(s.process)}${s.title ? " — " + s.title : ""}`
      : STATE_LABELS[s.state] || s.state;
  const lines = [`## ${state.date} ${detail.time}`, "", `- **Ventana:** ${win}`];
  if (detail.shot && detail.shot.ocr_text) {
    lines.push("", "### Texto en pantalla", "", "```text", detail.shot.ocr_text, "```");
  }
  if (detail.audio && detail.audio.length) {
    lines.push("", "### Audio (±1 min)", "");
    for (const a of detail.audio) {
      lines.push(`- **${hhmmss(a.start)}–${hhmmss(a.end)} · ${a.who}:** ${a.text}`);
    }
  }
  return lines.join("\n") + "\n";
}

async function showDetail(ts, shotId = null) {
  const targetTs = Math.round(ts);
  state.cursor = targetTs;
  saveUrl();
  updateCursorLine();
  const query = shotId ? `/api/detail?ts=${targetTs}&shot_id=${shotId}` : `/api/detail?ts=${targetTs}`;
  let body;
  try {
    ({ body } = await api(query));
  } catch (e) {
    setLoadStatus(`No se pudo cargar el detalle: ${e.message}`, true);
    return;
  }
  if (state.cursor !== targetTs) return;
  setLoadStatus("");
  if (body.ts && body.ts !== state.cursor) {
    state.cursor = body.ts;
    saveUrl();
    updateCursorLine();
  }
  state.detail = body;
  const panel = document.getElementById("detail");
  panel.hidden = false;
  document.getElementById("detail-time").textContent = body.time;
  const s = body.session;
  document.getElementById("detail-window").textContent = !s ? "Sin datos de ventana"
    : s.state === "active" ? `${prettyApp(s.process)}${s.title ? " — " + s.title : ""}` : STATE_LABELS[s.state] || s.state;
  renderQuickExclusions(s);
  const fig = document.getElementById("detail-shot");
  fig.replaceChildren();
  if (body.shot && body.shot.url) {
    const img = el("img", {
      src: body.shot.url,
      alt: `Captura de las ${body.shot.time}`,
      class: "zoomable",
      title: "Clic para ampliar",
      onclick: openLightbox,
    });
    const capChildren = [`Captura de las ${body.shot.time} · monitor ${body.shot.monitor}`];
    if (body.shot.monitors && body.shot.monitors.length > 1) {
      capChildren.push(` (${body.shot.monitors.length} monitores)`);
    }
    fig.append(img, el("figcaption", {}, ...capChildren));
  } else if (body.shot) {
    fig.append(el("p", { class: "muted", text: `Captura de las ${body.shot.time}: imagen ya purgada por la retención.` }));
  } else {
    fig.append(el("p", { class: "muted", text: "No hay captura en los 2 minutos anteriores." }));
  }
  const note = body.shot && body.shot.ocr_note ? `(${body.shot.ocr_note})\n` : "";
  document.getElementById("detail-ocr").textContent = note + ((body.shot && body.shot.ocr_text) || (note ? "" : "Sin texto."));
  const audio = document.getElementById("detail-audio");
  audio.replaceChildren();
  if (!body.audio.length) audio.append(el("p", { class: "muted", text: "Sin audio en ese momento." }));
  for (const a of body.audio) {
    const canTag = a.source !== "mic" && (a.has_embedding || a.speaker_id) && a.segment_ids && a.segment_ids.length;
    const tagBtn = canTag
      ? el("button", {
          type: "button",
          class: "tag-btn",
          title: "Identificar voz",
          text: a.speaker_name ? "✎" : "Etiquetar",
          onclick: () => openSpeakerPicker({
            segmentIds: a.segment_ids,
            currentSpeaker: a.speaker_name,
            currentSpeakerId: a.speaker_id,
            reidentifyAllDefault: true,
            onSaved: async () => {
              await load(true);
              await showDetail(state.cursor);
            },
          }),
        })
      : null;
    audio.append(el("div", { class: "audio-item" },
      el("div", { class: "when" },
        el("span", { text: `${hhmmss(a.start)}–${hhmmss(a.end)} · ${formatAudioWho(a)}` }),
        el("span", {}, makeClipButton(a.clip_id), tagBtn),
      ),
      el("div", { text: a.text })));
  }
  if (!lightboxEl.hidden) renderLightbox(body.shot);
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function closeDetail() {
  closeLightbox();
  document.getElementById("detail").hidden = true;
  state.cursor = null;
  state.detail = null;
  saveUrl();
  updateCursorLine();
}

// --- wiring -----------------------------------------------------------------------

document.getElementById("prev").addEventListener("click", () => shiftDate(-1));
document.getElementById("next").addEventListener("click", () => shiftDate(1));
document.getElementById("today").addEventListener("click", () => navigateDate(new Date().toLocaleDateString("sv-SE")));
dateInput.addEventListener("change", () => {
  if (!dateInput.value) return;
  navigateDate(dateInput.value);
});
document.querySelectorAll("[data-range]").forEach((b) => b.addEventListener("click", () => setRange(b.dataset.range)));
document.querySelectorAll("[data-list]").forEach((b) => b.addEventListener("click", () => {
  state.list = b.dataset.list;
  saveUrl();
  render();
}));
document.getElementById("detail-close").addEventListener("click", closeDetail);
document.getElementById("detail-copy-ocr").addEventListener("click", (ev) => {
  const txt = state.detail?.shot?.ocr_text || "";
  copyText(txt || "Sin texto.", ev.currentTarget);
});
document.getElementById("detail-copy-audio").addEventListener("click", (ev) => {
  const items = state.detail?.audio || [];
  const txt = items.map((a) => `[${hhmmss(a.start)}–${hhmmss(a.end)}] ${a.who}: ${a.text}`).join("\n");
  copyText(txt || "Sin audio.", ev.currentTarget);
});
document.getElementById("detail-copy-md").addEventListener("click", (ev) => {
  if (!state.detail) return;
  copyText(buildDetailMarkdown(state.detail), ev.currentTarget);
});
document.getElementById("lb-prev").addEventListener("click", () => {
  const prevId = state.detail?.shot?.prev_id;
  if (prevId) showDetail(state.cursor || state.detail.ts, prevId);
});
document.getElementById("lb-next").addEventListener("click", () => {
  const nextId = state.detail?.shot?.next_id;
  if (nextId) showDetail(state.cursor || state.detail.ts, nextId);
});
document.getElementById("lb-close").addEventListener("click", closeLightbox);
lightboxEl.addEventListener("click", (ev) => { if (ev.target === lightboxEl) closeLightbox(); });
document.addEventListener("keydown", (ev) => {
  if (!lightboxEl.hidden) {
    if (ev.key === "Escape") closeLightbox();
    else if (ev.key === "ArrowLeft" && state.detail?.shot?.prev_id) {
      showDetail(state.cursor || state.detail.ts, state.detail.shot.prev_id);
    } else if (ev.key === "ArrowRight" && state.detail?.shot?.next_id) {
      showDetail(state.cursor || state.detail.ts, state.detail.shot.next_id);
    } else return;
    ev.preventDefault();
    return;
  }
  if (ev.target.closest("input, select, textarea") || !state.data || !state.view) return;
  const [vs, ve] = state.view;
  if (ev.key === "ArrowLeft") shiftDate(-1);
  else if (ev.key === "ArrowRight") shiftDate(1);
  else if (ev.key === "+" || ev.key === "=") zoomAround((vs + ve) / 2, 0.7);
  else if (ev.key === "-") zoomAround((vs + ve) / 2, 1.4);
  else if (ev.key === "Escape") {
    if (!document.getElementById("detail").hidden) closeDetail();
    else setRange("workday");
  }
  else return;
  ev.preventDefault();
});
window.addEventListener("resize", () => render());
setInterval(() => {
  if (state.date === new Date().toLocaleDateString("sv-SE")) load(true);
}, 60000);
load();
