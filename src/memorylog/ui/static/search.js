"use strict";

const KIND_LABEL = { title: "Ventana", audio: "Audio", ocr: "Pantalla" };
const form = document.getElementById("search-form");

async function runSearch(ev) {
  ev?.preventDefault();
  const q = document.getElementById("q").value.trim();
  if (!q) return;
  const p = new URLSearchParams({ q, kind: document.getElementById("kind").value });
  const start = document.getElementById("start").value;
  const end = document.getElementById("end").value;
  if (start) p.set("start", start);
  if (end) p.set("end", end);
  history.replaceState(null, "", `/search?${p}`);
  const list = document.getElementById("results");
  const count = document.getElementById("count");
  list.replaceChildren();
  try {
    const { body } = await api(`/api/search?${p}`);
    count.textContent = body.length ? `${body.length} resultados (más recientes primero)` : "Sin resultados.";
    for (const h of body) {
      const tab = h.kind === "audio" ? "audio" : "combined";
      const link = el("a", { href: `/day?date=${encodeURIComponent(h.date)}&ts=${h.ts}&tab=${tab}` }, `${h.date} ${h.time}`);
      list.append(el("li", {},
        el("div", { class: "meta" }, link, ` · ${KIND_LABEL[h.kind] || h.kind}${h.who ? " · " + h.who : ""}`),
        el("div", {}, highlighted(h.snippet))));
    }
  } catch (e) {
    count.textContent = e.message;
  }
}

const initial = new URLSearchParams(location.search);
if (initial.get("q")) {
  document.getElementById("q").value = initial.get("q");
  document.getElementById("kind").value = initial.get("kind") || "all";
  document.getElementById("start").value = initial.get("start") || "";
  document.getElementById("end").value = initial.get("end") || "";
  runSearch();
}
form.addEventListener("submit", runSearch);
