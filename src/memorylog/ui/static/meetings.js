"use strict";

const params = new URLSearchParams(location.search);
const mState = {
  meetings: [],
  selectedId: params.get("id") ? Number(params.get("id")) : null,
  detail: null,
  lbIndex: -1,
};

const listEl = document.getElementById("meetings-list");
const detailEl = document.getElementById("meeting-detail");
const startInput = document.getElementById("m-start");
const endInput = document.getElementById("m-end");
const countEl = document.getElementById("m-count");
const lbEl = document.getElementById("m-lightbox");

function isoDaysAgo(days) {
  const d = new Date();
  d.setDate(d.getDate() - days);
  return d.toLocaleDateString("sv-SE");
}

function meetingLabel(m) {
  return m.service || prettyApp(m.app);
}

function saveMeetingUrl() {
  const p = new URLSearchParams();
  if (mState.selectedId) p.set("id", String(mState.selectedId));
  if (startInput.value) p.set("start", startInput.value);
  if (endInput.value) p.set("end", endInput.value);
  const q = p.toString();
  history.replaceState(null, "", q ? `/meetings?${q}` : "/meetings");
}

function buildMarkdown(detail) {
  const m = detail.meeting;
  const title = m.title || `Reunión (${meetingLabel(m)})`;
  const lines = [
    `# ${title}`,
    "",
    `- **Fecha:** ${m.date} ${m.start_time}–${m.end_time} (${duration(m.duration_ms)})`,
    `- **Aplicación:** ${meetingLabel(m)}`,
  ];
  if (m.notes) {
    lines.push("", "## Notas", "", m.notes);
  }
  lines.push("", "## Transcripción", "");
  if (!detail.transcript.length) {
    lines.push("_Sin audio transcrito._");
  } else {
    for (const s of detail.transcript) {
      const lang = s.language ? ` (${s.language})` : "";
      lines.push(`- **${s.time} · ${s.speaker}${lang}:** ${s.text}`);
    }
  }
  return lines.join("\n") + "\n";
}

function renderList() {
  listEl.replaceChildren();
  if (!mState.meetings.length) {
    listEl.append(el("p", { class: "muted", text: "Sin reuniones en este rango." }));
    return;
  }
  for (const m of mState.meetings) {
    const active = m.id === mState.selectedId;
    const heading = m.title ? `${m.title}` : `Reunión · ${meetingLabel(m)}`;
    const segText = m.segment_count
      ? `${m.segment_count} seg. · ${duration(m.speech_ms || 0)} voz`
      : "sin audio";
    const card = el(
      "button",
      {
        type: "button",
        class: `meeting-item${active ? " active" : ""}`,
        onclick: () => selectMeeting(m.id),
      },
      el("div", { class: "meeting-item-top" },
        el("strong", { text: heading }),
        m.open ? el("span", { class: "badge live", text: "En curso" }) : null,
      ),
      el("div", { class: "meeting-item-meta muted", text: `${m.date} · ${m.start_time}–${m.end_time} (${duration(m.duration_ms)})` }),
      el("div", { class: "meeting-item-meta muted", text: `${meetingLabel(m)} · ${segText}` }),
    );
    listEl.append(card);
  }
}

function openLightbox(idx) {
  const shots = mState.detail?.shots || [];
  if (idx < 0 || idx >= shots.length) return;
  mState.lbIndex = idx;
  const s = shots[idx];
  document.getElementById("mlb-img").setAttribute("src", s.url);
  document.getElementById("mlb-img").setAttribute("alt", `Captura de las ${s.time}`);
  document.getElementById("mlb-caption").textContent = `${s.time} · monitor ${s.monitor} (${idx + 1}/${shots.length})`;
  document.getElementById("mlb-prev").disabled = idx <= 0;
  document.getElementById("mlb-next").disabled = idx >= shots.length - 1;
  lbEl.hidden = false;
}

function closeLightbox() {
  lbEl.hidden = true;
  mState.lbIndex = -1;
}

function renderDetail(detail) {
  const previous = mState.detail;
  mState.detail = detail;
  const m = detail.meeting;
  detailEl.hidden = false;
  document.getElementById("md-heading").textContent = m.title || `Reunión (${meetingLabel(m)})`;
  const openTag = m.open ? " · en curso" : "";
  document.getElementById("md-meta").textContent =
    `${m.date} · ${m.start_time}–${m.end_time} (${duration(m.duration_ms)}) · ${meetingLabel(m)}${openTag}`;
  document.getElementById("md-day-link").setAttribute(
    "href", `/day?date=${encodeURIComponent(m.date)}&ts=${m.start}&tab=audio`
  );
  const titleInput = document.getElementById("md-title");
  const notesInput = document.getElementById("md-notes");
  const statusEl = document.getElementById("md-save-status");
  // Re-rendering the same meeting (e.g. after labelling a voice) must not discard
  // unsaved edits: compare the inputs with what was last loaded/saved.
  const prev = previous && previous.meeting.id === m.id ? previous.meeting : null;
  const dirty =
    prev && (titleInput.value !== (prev.title || "") || notesInput.value !== (prev.notes || ""));
  if (dirty) {
    statusEl.textContent = "Cambios sin guardar.";
    statusEl.className = "muted";
  } else {
    titleInput.value = m.title || "";
    notesInput.value = m.notes || "";
    statusEl.textContent = "";
    statusEl.className = "";
  }

  const shotsWrap = document.getElementById("md-shots-wrap");
  const shotsBox = document.getElementById("md-shots");
  shotsBox.replaceChildren();
  if (detail.shots.length) {
    shotsWrap.hidden = false;
    detail.shots.forEach((s, idx) => {
      const thumb = el(
        "button",
        { type: "button", class: "shot-thumb", onclick: () => openLightbox(idx) },
        el("img", { src: s.url, alt: `Captura de las ${s.time}`, loading: "lazy" }),
        el("span", { class: "muted", text: `${s.time} · m${s.monitor}` }),
      );
      shotsBox.append(thumb);
    });
  } else {
    shotsWrap.hidden = true;
  }

  const partBox = document.getElementById("md-participants");
  partBox.replaceChildren();
  const participants = detail.participants || [];
  if (participants.length) {
    partBox.hidden = false;
    for (const p of participants) {
      const isMe = p.source === "mic";
      const canLabel = !isMe && (p.has_embedding || p.speaker_id) && p.segment_ids && p.segment_ids.length;
      const dot = el("span", { class: "dot" });
      dot.style.background = isMe ? cssVar("--accent") : speakerColor(p.label);
      const chip = el(
        canLabel ? "button" : "span",
        {
          type: canLabel ? "button" : null,
          class: `participant-chip${isMe ? " me" : ""}${p.cluster_id ? " unknown" : ""}`,
          title: canLabel ? "Clic para identificar esta voz" : null,
          onclick: canLabel
            ? () => openSpeakerPicker({
                segmentIds: p.segment_ids,
                currentSpeaker: p.speaker_id ? p.label : null,
                currentSpeakerId: p.speaker_id,
                clusterLabel: p.cluster_id,
                clusterSegmentIds: p.cluster_id ? p.segment_ids : [],
                reidentifyRange: [m.start, m.end],
                speakers: detail.speakers || [],
                onSaved: () => selectMeeting(m.id),
              })
            : null,
        },
        dot,
        `${p.label} · ${duration(p.speech_ms)}`,
        canLabel ? el("span", { class: "muted", text: " ✎" }) : null,
      );
      const clipBtn = makeClipButton(p.clip_id);
      partBox.append(clipBtn ? el("span", { class: "participant-item" }, chip, clipBtn) : chip);
    }
  } else {
    partBox.hidden = true;
  }

  const trBox = document.getElementById("md-transcript");
  trBox.replaceChildren();
  if (!detail.transcript.length) {
    trBox.append(el("p", { class: "muted", text: "Sin audio transcrito para esta reunión." }));
  } else {
    for (const s of detail.transcript) {
      const isMe = s.source === "mic";
      const lang = s.language ? ` (${s.language})` : "";
      const jump = el("a", {
        href: `/day?date=${encodeURIComponent(m.date)}&ts=${s.start}&tab=audio`,
        class: "muted",
        text: s.time,
      });
      const canLabel = !isMe && (s.has_embedding || s.speaker_id) && s.segment_ids && s.segment_ids.length;
      const badge = canLabel
        ? el("button", {
            type: "button",
            class: "speaker-badge-btn",
            title: "Identificar o corregir persona",
            onclick: () => openSpeakerPicker({
              segmentIds: s.segment_ids,
              currentSpeaker: s.speaker_id ? s.speaker : null,
              currentSpeakerId: s.speaker_id,
              clusterLabel: s.cluster_id,
              clusterSegmentIds: s.cluster_segment_ids || [],
              reidentifyRange: [m.start, m.end],
              speakers: detail.speakers || [],
              onSaved: () => selectMeeting(m.id),
            }),
          },
            el("span", { class: "speaker-badge", text: `${s.speaker}${lang}` }),
            el("span", { class: "muted", text: " ✎" }),
          )
        : el("span", { class: `speaker-badge${isMe ? " me" : ""}`, text: `${s.speaker}${lang}` });
      trBox.append(
        el("div", { class: `transcript-row${isMe ? " speaker-me" : " speaker-other"}` },
          el("div", { class: "transcript-meta" },
            badge,
            el("span", { class: "transcript-meta-right" },
              makeClipButton(s.clip_id),
              " ",
              jump,
            ),
          ),
          el("p", { text: s.text }),
        ),
      );
    }
  }
}

async function selectMeeting(id) {
  mState.selectedId = id;
  saveMeetingUrl();
  renderList();
  try {
    const { body } = await api(`/api/meetings/${id}`);
    if (mState.selectedId !== id) return;
    renderDetail(body);
  } catch (e) {
    detailEl.hidden = false;
    document.getElementById("md-heading").textContent = "Error al cargar la reunión";
    document.getElementById("md-meta").textContent = e.message;
  }
}

async function loadMeetings() {
  const p = new URLSearchParams();
  if (startInput.value) p.set("start", startInput.value);
  if (endInput.value) p.set("end", endInput.value);
  saveMeetingUrl();
  try {
    const { body } = await api(`/api/meetings?${p}`);
    mState.meetings = body.meetings || [];
    const n = mState.meetings.length;
    countEl.textContent = n ? `${n} reunión${n === 1 ? "" : "es"}` : "Sin reuniones";
    renderList();
    if (mState.selectedId && mState.meetings.some((m) => m.id === mState.selectedId)) {
      await selectMeeting(mState.selectedId);
    } else if (mState.meetings.length) {
      await selectMeeting(mState.meetings[0].id);
    } else {
      detailEl.hidden = true;
    }
  } catch (e) {
    countEl.textContent = e.message;
  }
}

document.getElementById("m-filter").addEventListener("click", () => {
  document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
  loadMeetings();
});

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", b === btn));
    const v = btn.dataset.preset;
    if (v === "all") {
      startInput.value = "";
      endInput.value = "";
    } else {
      startInput.value = isoDaysAgo(Number(v) - 1);
      endInput.value = isoDaysAgo(0);
    }
    loadMeetings();
  });
});

document.getElementById("md-meta-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!mState.selectedId) return;
  const statusEl = document.getElementById("md-save-status");
  const saveBtn = document.getElementById("md-save");
  saveBtn.disabled = true;
  statusEl.textContent = "Guardando…";
  statusEl.className = "muted";
  try {
    const payload = {
      title: document.getElementById("md-title").value,
      notes: document.getElementById("md-notes").value,
    };
    const { status, body } = await api(`/api/meetings/${mState.selectedId}`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (status === 200 && body.ok) {
      statusEl.textContent = "Guardado.";
      statusEl.className = "ok";
      if (body.meeting && mState.detail) {
        mState.detail.meeting = { ...mState.detail.meeting, ...body.meeting };
        const idx = mState.meetings.findIndex((m) => m.id === mState.selectedId);
        if (idx >= 0) mState.meetings[idx] = { ...mState.meetings[idx], ...body.meeting };
        document.getElementById("md-heading").textContent =
          mState.detail.meeting.title || `Reunión (${meetingLabel(mState.detail.meeting)})`;
        renderList();
      }
    } else {
      statusEl.textContent = body.detail || "No se pudo guardar.";
      statusEl.className = "fail";
    }
  } catch (e) {
    statusEl.textContent = e.message;
    statusEl.className = "fail";
  } finally {
    saveBtn.disabled = false;
  }
});

document.getElementById("md-copy-md").addEventListener("click", (ev) => {
  if (!mState.detail) return;
  copyText(buildMarkdown(mState.detail), ev.currentTarget);
});

document.getElementById("md-copy-transcript").addEventListener("click", (ev) => {
  if (!mState.detail) return;
  const text = mState.detail.transcript.map((s) => `[${s.time}] ${s.speaker}: ${s.text}`).join("\n");
  copyText(text || "Sin audio transcrito.", ev.currentTarget);
});

document.getElementById("mlb-prev").addEventListener("click", () => openLightbox(mState.lbIndex - 1));
document.getElementById("mlb-next").addEventListener("click", () => openLightbox(mState.lbIndex + 1));
document.getElementById("mlb-close").addEventListener("click", closeLightbox);
lbEl.addEventListener("click", (ev) => { if (ev.target === lbEl) closeLightbox(); });
document.addEventListener("keydown", (ev) => {
  if (lbEl.hidden) return;
  if (ev.key === "Escape") closeLightbox();
  else if (ev.key === "ArrowLeft") openLightbox(mState.lbIndex - 1);
  else if (ev.key === "ArrowRight") openLightbox(mState.lbIndex + 1);
  else return;
  ev.preventDefault();
});

if (params.get("start")) startInput.value = params.get("start");
if (params.get("end")) endInput.value = params.get("end");
loadMeetings();
