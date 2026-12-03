"use strict";

const bannerEl = document.getElementById("spk-banner");
const warningsEl = document.getElementById("spk-warnings");
const listEl = document.getElementById("spk-list");
const statsEl = document.getElementById("spk-stats");
const recentEl = document.getElementById("spk-recent");

let spState = {
  speakers: [],
  model: "",
  model_present: false,
  enabled: true,
};

function renderBanner(data) {
  bannerEl.replaceChildren();
  const title = el("div", { class: "speaker-banner-row" },
    el("strong", { text: `Modelo de voces: ${data.model}` }),
    el("span", {
      class: `badge ${data.model_present ? "ok" : "warn"}`,
      text: data.model_present ? "Descargado" : "No descargado",
    }),
    el("span", {
      class: "muted",
      text: data.enabled ? `Activo · umbral ${data.threshold}` : "Desactivado en Ajustes",
    }),
  );
  bannerEl.append(title);
  if (!data.model_present) {
    bannerEl.append(
      el("p", { class: "muted hint" },
        "Para generar vectores de voz automáticamente en segundo plano, descarga el modelo una vez: ",
        el("code", { text: `uv run memorylog speakers download-model --model ${data.model}` }),
      ),
    );
  }
}

function renderSpeakersList(speakers) {
  listEl.replaceChildren();
  if (!speakers.length) {
    listEl.append(el("p", {
      class: "muted",
      text: "Todavía no hay personas registradas. Etiqueta una voz desde Día, Reuniones o sube un WAV.",
    }));
    return;
  }

  for (const sp of speakers) {
    const dot = el("span", { class: "dot" });
    dot.style.background = speakerColor(sp.name);
    const meta = `${sp.sample_count} muestra${sp.sample_count === 1 ? "" : "s"} · ${sp.segment_count} segmento${sp.segment_count === 1 ? "" : "s"}`;
    const statusLine = el("span", { class: "muted", text: "" });

    const renameBtn = el("button", { type: "button", class: "btn-subtle", text: "Renombrar" });
    const renameRow = el("form", { class: "inline-edit-row", hidden: true });
    const renameInput = el("input", { type: "text", maxlength: "60", value: sp.name });
    const renameSave = el("button", { type: "submit", class: "primary", text: "OK" });
    const renameCancel = el("button", {
      type: "button",
      class: "btn-subtle",
      text: "Cancelar",
      onclick: () => { renameRow.hidden = true; },
    });
    renameRow.append(renameInput, renameSave, renameCancel);
    renameBtn.addEventListener("click", () => {
      renameRow.hidden = !renameRow.hidden;
      if (!renameRow.hidden) {
        renameInput.value = sp.name;
        renameInput.focus();
      }
    });
    renameRow.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const name = renameInput.value.trim();
      if (!name) return;
      renameSave.disabled = true;
      try {
        const { status, body } = await api(`/api/speakers/${sp.id}/rename`, {
          method: "POST",
          body: JSON.stringify({ name }),
        });
        if (status === 200 && body.ok) await loadSpeakers();
        else {
          statusLine.textContent = body.detail || "No se pudo renombrar.";
          renameSave.disabled = false;
        }
      } catch (e) {
        statusLine.textContent = e.message;
        renameSave.disabled = false;
      }
    });

    const others = speakers.filter((o) => o.id !== sp.id);
    let mergeControl = null;
    if (others.length) {
      const mergeSel = el("select", {},
        el("option", { value: "", text: "Fusionar en…" }),
        ...others.map((o) => el("option", { value: String(o.id), text: o.name })),
      );
      mergeSel.addEventListener("change", async () => {
        const targetId = Number(mergeSel.value);
        if (!targetId) return;
        const targetObj = others.find((o) => o.id === targetId);
        if (!confirm(`¿Fusionar '${sp.name}' dentro de '${targetObj?.name}'?`)) {
          mergeSel.value = "";
          return;
        }
        try {
          const { status, body } = await api(`/api/speakers/${sp.id}/merge`, {
            method: "POST",
            body: JSON.stringify({ target_id: targetId }),
          });
          if (status === 200 && body.ok) await loadSpeakers();
          else statusLine.textContent = body.detail || "No se pudo fusionar.";
        } catch (e) {
          statusLine.textContent = e.message;
        }
      });
      mergeControl = mergeSel;
    }

    const delBtn = el("button", {
      type: "button",
      class: "btn-subtle danger-text",
      text: "Eliminar",
      onclick: async () => {
        if (!confirm(`¿Eliminar el perfil '${sp.name}'? Sus segmentos quedarán sin etiqueta.`)) return;
        delBtn.disabled = true;
        try {
          const { status, body } = await api(`/api/speakers/${sp.id}/delete`, {
            method: "POST",
            body: JSON.stringify({}),
          });
          if (status === 200 && body.ok) await loadSpeakers();
          else {
            statusLine.textContent = body.detail || "No se pudo eliminar.";
            delBtn.disabled = false;
          }
        } catch (e) {
          statusLine.textContent = e.message;
          delBtn.disabled = false;
        }
      },
    });

    listEl.append(
      el("div", { class: "speaker-card" },
        el("div", { class: "speaker-card-head" },
          el("div", { class: "speaker-card-title" }, dot, el("strong", { text: sp.name })),
          el("span", { class: "muted", text: meta }),
        ),
        el("div", { class: "speaker-card-actions" },
          renameBtn,
          mergeControl,
          delBtn,
          statusLine,
        ),
        renameRow,
      ),
    );
  }
}

function renderRecent(items) {
  recentEl.replaceChildren();
  if (!items.length) {
    recentEl.append(el("p", {
      class: "muted",
      text: "No hay segmentos recientes pendientes de identificar.",
    }));
    return;
  }
  for (const item of items) {
    const tagBtn = el("button", {
      type: "button",
      class: "tag-btn",
      text: "Etiquetar",
      onclick: () => openSpeakerPicker({
        segmentIds: [item.id],
        reidentifyAllDefault: true,
        speakers: spState.speakers,
        onSaved: () => loadSpeakers(),
      }),
    });
    const jump = el("a", {
      href: `/day?date=${encodeURIComponent(item.date)}&ts=${item.start}&tab=audio`,
      class: "muted",
      text: `${item.date} ${item.time}`,
    });
    recentEl.append(
      el("div", { class: "recent-clip-row" },
        el("div", { class: "recent-clip-meta" },
          jump,
          el("span", { class: "muted", text: ` · ${prettyApp(item.process)}` }),
          item.language ? el("span", { class: "muted", text: ` (${item.language})` }) : null,
          makeClipButton(item.clip_id),
          tagBtn,
        ),
        el("p", { text: item.text }),
      ),
    );
  }
}

function renderWarnings(pairs) {
  if (!warningsEl) return;
  warningsEl.replaceChildren();
  if (!pairs || !pairs.length) {
    warningsEl.hidden = true;
    return;
  }
  warningsEl.hidden = false;
  warningsEl.append(
    el("h2", { text: "Posibles voces duplicadas o muy parecidas" }),
    el("p", {
      class: "muted hint",
      text: "Estos perfiles tienen vectores muy cercanos; si son la misma persona conviene fusionarlos.",
    }),
  );
  const wrap = el("div", { class: "similar-pairs-list" });
  for (const p of pairs) {
    const mergeBtn = el("button", {
      type: "button",
      class: "btn-subtle",
      text: `Fusionar «${p.name_b}» en «${p.name_a}»`,
      onclick: async () => {
        if (!confirm(`¿Fusionar '${p.name_b}' dentro de '${p.name_a}'?`)) return;
        mergeBtn.disabled = true;
        try {
          const { status, body } = await api(`/api/speakers/${p.id_b}/merge`, {
            method: "POST",
            body: JSON.stringify({ target_id: p.id_a }),
          });
          if (status === 200 && body.ok) await loadSpeakers();
          else mergeBtn.disabled = false;
        } catch {
          mergeBtn.disabled = false;
        }
      },
    });
    wrap.append(
      el("div", { class: "similar-pair-row" },
        el("span", { text: `${p.name_a} ↔ ${p.name_b} (similitud ${p.similarity.toFixed(2)})` }),
        mergeBtn,
      ),
    );
  }
  warningsEl.append(wrap);
}

async function loadSpeakers() {
  try {
    const { body } = await api("/api/speakers");
    spState = body;
    renderBanner(body);
    renderWarnings(body.similar_pairs || []);
    const st = body.stats || {};
    statsEl.textContent = `${st.identified || 0}/${st.with_embedding || 0} segmentos identificados`;
    renderSpeakersList(body.speakers || []);
    renderRecent(body.recent_unidentified || []);
  } catch (e) {
    bannerEl.replaceChildren(el("p", { class: "fail", text: e.message || "Error cargando voces." }));
  }
}

document.getElementById("spk-enroll-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const nameInput = document.getElementById("spk-enroll-name");
  const fileInput = document.getElementById("spk-enroll-file");
  const btn = document.getElementById("spk-enroll-btn");
  const statusEl = document.getElementById("spk-enroll-status");
  const name = nameInput.value.trim();
  const file = fileInput.files && fileInput.files[0];
  if (!name || !file) return;
  btn.disabled = true;
  statusEl.textContent = "Procesando WAV…";
  statusEl.className = "muted";
  try {
    const buf = await file.arrayBuffer();
    const res = await fetch(`/api/speakers/enroll-wav?name=${encodeURIComponent(name)}`, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "audio/wav",
        "X-CSRF-Token": CSRF,
      },
      body: buf,
    });
    const body = res.headers.get("content-type")?.includes("json") ? await res.json() : { detail: await res.text() };
    if (res.ok && body.ok) {
      statusEl.textContent = `Registrado '${body.speaker.name}' (${body.speaker.sample_count} muestras).`;
      statusEl.className = "ok";
      nameInput.value = "";
      fileInput.value = "";
      await loadSpeakers();
    } else {
      statusEl.textContent = body.detail || "No se pudo registrar.";
      statusEl.className = "fail";
    }
  } catch (e) {
    statusEl.textContent = e.message || "Error al subir el WAV.";
    statusEl.className = "fail";
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("spk-reid-btn").addEventListener("click", async () => {
  const btn = document.getElementById("spk-reid-btn");
  const statusEl = document.getElementById("spk-reid-status");
  const all = document.getElementById("spk-reid-all").checked;
  btn.disabled = true;
  statusEl.textContent = "Re-identificando…";
  statusEl.className = "muted";
  try {
    const { status, body } = await api("/api/speakers/reidentify", {
      method: "POST",
      body: JSON.stringify({ only_unassigned: !all }),
    });
    if (status === 200 && body.ok) {
      statusEl.textContent = `${body.updated} segmento(s) actualizado(s).`;
      statusEl.className = "ok";
      await loadSpeakers();
    } else {
      statusEl.textContent = body.detail || "No se pudo re-identificar.";
      statusEl.className = "fail";
    }
  } catch (e) {
    statusEl.textContent = e.message || "Error.";
    statusEl.className = "fail";
  } finally {
    btn.disabled = false;
  }
});

loadSpeakers();
