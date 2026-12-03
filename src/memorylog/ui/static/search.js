"use strict";

const KIND_LABEL = { title: "Ventana", audio: "Audio", ocr: "Pantalla", meeting: "Reunión" };
const PAGE_SIZE = 50;
const form = document.getElementById("search-form");
const loadMoreBtn = document.getElementById("load-more");
const listEl = document.getElementById("results");
const countEl = document.getElementById("count");
const semBarEl = document.getElementById("semantic-bar");
const modeEl = document.getElementById("mode");

const sState = {
  shown: 0,
  rawTotal: 0,
  nextAfter: null,
  nextOffset: 0,
  hasMore: false,
  baseParams: null,
};

function isoDaysAgo(days) {
  const d = new Date();
  d.setDate(d.getDate() - days);
  return d.toLocaleDateString("sv-SE");
}

function buildParams() {
  const q = document.getElementById("q").value.trim();
  const p = new URLSearchParams({
    q,
    mode: modeEl ? modeEl.value : "keyword",
    kind: document.getElementById("kind").value,
    sort: document.getElementById("sort").value,
  });
  const app = document.getElementById("app").value.trim();
  const speaker = document.getElementById("speaker").value.trim();
  const start = document.getElementById("start").value;
  const end = document.getElementById("end").value;
  if (app) p.set("app", app);
  if (speaker) p.set("speaker", speaker);
  if (start) p.set("start", start);
  if (end) p.set("end", end);
  return p;
}

function appendHits(hits) {
  for (const h of hits) {
    const href = h.kind === "meeting" && h.meeting_id
      ? `/meetings?id=${encodeURIComponent(String(h.meeting_id))}`
      : `/day?date=${encodeURIComponent(h.date)}&ts=${h.ts}&tab=${h.kind === "audio" ? "audio" : "combined"}`;
    const span = h.count > 1 && h.end_time && h.end_time !== h.time ? `${h.time}–${h.end_time}` : h.time;
    const link = el("a", { href }, `${h.date} ${span}`);
    const badge = h.count > 1 ? el("span", { class: "badge count", text: `×${h.count}` }) : null;
    const scoreBadge = h.score != null
      ? el("span", { class: "badge count", text: `${Math.round(h.score * 100)}%` })
      : null;
    listEl.append(el("li", {},
      el("div", { class: "meta" }, link, ` · ${KIND_LABEL[h.kind] || h.kind}${h.who ? " · " + h.who : ""}`, badge, scoreBadge),
      el("div", {}, highlighted(h.snippet))));
  }
}

function updateCount(sort, mode) {
  if (!sState.shown) {
    countEl.textContent = "Sin resultados.";
    return;
  }
  const orderText = mode === "semantic"
    ? "por similitud"
    : mode === "hybrid"
      ? "relevancia híbrida"
      : sort === "relevance" ? "por relevancia" : "más recientes primero";
  const rawNote = sState.rawTotal > sState.shown ? ` (${sState.rawTotal} coincidencias agrupadas)` : "";
  const moreNote = sState.hasMore ? " · hay más" : "";
  countEl.textContent = `${sState.shown} resultado${sState.shown === 1 ? "" : "s"}${rawNote} (${orderText})${moreNote}`;
}

async function fetchPage(append) {
  const p = new URLSearchParams(sState.baseParams);
  p.set("paged", "1");
  p.set("limit", String(PAGE_SIZE));
  const sort = p.get("sort") || "recent";
  const mode = p.get("mode") || "keyword";
  if (append) {
    if (mode === "keyword" && sort === "recent" && sState.nextAfter) p.set("after", sState.nextAfter);
    else if (sState.nextOffset) p.set("offset", String(sState.nextOffset));
  }
  loadMoreBtn.disabled = true;
  try {
    const { body } = await api(`/api/search?${p}`);
    const hits = Array.isArray(body) ? body : (body.hits || []);
    if (!append) {
      listEl.replaceChildren();
      sState.shown = 0;
      sState.rawTotal = 0;
    }
    appendHits(hits);
    sState.shown += hits.length;
    sState.rawTotal += Array.isArray(body) ? hits.length : (body.raw_count || hits.length);
    sState.hasMore = !Array.isArray(body) && Boolean(body.has_more);
    sState.nextAfter = Array.isArray(body) ? null : body.next_after;
    sState.nextOffset = Array.isArray(body) ? 0 : (body.next_offset || 0);
    loadMoreBtn.hidden = !sState.hasMore;
    updateCount(sort, mode);
  } catch (e) {
    countEl.textContent = e.message;
    loadMoreBtn.hidden = true;
  } finally {
    loadMoreBtn.disabled = false;
  }
}

async function runSearch(ev) {
  ev?.preventDefault();
  const q = document.getElementById("q").value.trim();
  if (!q) return;
  const p = buildParams();
  history.replaceState(null, "", `/search?${p}`);
  sState.baseParams = p;
  sState.nextAfter = null;
  sState.nextOffset = 0;
  await fetchPage(false);
}

document.querySelectorAll("[data-date-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-date-preset]").forEach((b) => b.classList.toggle("active", b === btn));
    const v = btn.dataset.datePreset;
    const startEl = document.getElementById("start");
    const endEl = document.getElementById("end");
    if (v === "all") {
      startEl.value = "";
      endEl.value = "";
    } else if (v === "today") {
      const today = isoDaysAgo(0);
      startEl.value = today;
      endEl.value = today;
    } else {
      startEl.value = isoDaysAgo(Number(v) - 1);
      endEl.value = isoDaysAgo(0);
    }
    if (document.getElementById("q").value.trim()) runSearch();
  });
});

for (const id of ["start", "end"]) {
  document.getElementById(id).addEventListener("change", () => {
    document.querySelectorAll("[data-date-preset]").forEach((b) => b.classList.remove("active"));
  });
}

loadMoreBtn.addEventListener("click", () => fetchPage(true));

async function loadSpeakersFilter(selected) {
  const sel = document.getElementById("speaker");
  if (!sel) return;
  try {
    const { body } = await api("/api/speakers");
    for (const sp of body.speakers || []) {
      if (!sp.name) continue;
      sel.append(el("option", { value: sp.name, text: sp.name }));
    }
    if (selected) sel.value = selected;
  } catch {
    // Best-effort: filter still works with "Todas las personas" and "Tú".
  }
}

document.getElementById("speaker")?.addEventListener("change", () => {
  if (document.getElementById("q").value.trim()) runSearch();
});

async function refreshSemanticBar() {
  if (!semBarEl) return;
  try {
    const { body } = await api("/api/search/semantic-status", { background: true });
    const mode = modeEl ? modeEl.value : "keyword";
    const pendingAudio = Math.max(0, (body.total_audio || 0) - (body.indexed_audio || 0));
    const pendingMeet = Math.max(0, (body.total_meetings || 0) - (body.indexed_meetings || 0));
    const hasPending = pendingAudio + pendingMeet > 0;
    if (!body.model_present && mode === "keyword") {
      semBarEl.hidden = true;
      return;
    }
    semBarEl.hidden = false;
    semBarEl.replaceChildren();
    if (!body.model_present) {
      semBarEl.append(
        el("span", { text: `Modelo semántico '${body.model}' no descargado: ` }),
        el("code", { text: `uv run memorylog search download-model --model ${body.model}` }),
      );
      return;
    }
    const statusText = `Índice semántico (${body.model}): ${body.indexed_audio || 0}/${body.total_audio || 0} audios · ${body.indexed_meetings || 0}/${body.total_meetings || 0} reuniones`;
    semBarEl.append(el("span", { text: statusText }));
    if (hasPending) {
      const idxBtn = el("button", {
        type: "button",
        class: "btn-subtle",
        text: "Indexar pendientes",
        onclick: async () => {
          idxBtn.disabled = true;
          idxBtn.textContent = "Indexando…";
          try {
            const { body: res } = await api("/api/search/reindex", { method: "POST", body: "{}" });
            await refreshSemanticBar();
            if (res.ok && document.getElementById("q").value.trim() && mode !== "keyword") {
              runSearch();
            }
          } catch (e) {
            idxBtn.textContent = e.message || "Error";
            idxBtn.disabled = false;
          }
        },
      });
      semBarEl.append(" ", idxBtn);
    }
  } catch {
    semBarEl.hidden = true;
  }
}

modeEl?.addEventListener("change", () => {
  refreshSemanticBar();
  if (document.getElementById("q").value.trim()) runSearch();
});

const initial = new URLSearchParams(location.search);
const initialSpeaker = initial.get("speaker") || "";
if (modeEl && initial.get("mode")) modeEl.value = initial.get("mode");
loadSpeakersFilter(initialSpeaker);
refreshSemanticBar();
if (initial.get("q")) {
  document.getElementById("q").value = initial.get("q");
  document.getElementById("kind").value = initial.get("kind") || "all";
  document.getElementById("app").value = initial.get("app") || "";
  if (initialSpeaker) document.getElementById("speaker").value = initialSpeaker;
  document.getElementById("sort").value = initial.get("sort") || "recent";
  document.getElementById("start").value = initial.get("start") || "";
  document.getElementById("end").value = initial.get("end") || "";
  runSearch();
}
form.addEventListener("submit", runSearch);
