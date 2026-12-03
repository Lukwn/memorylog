"use strict";

const STATE_TEXT = {
  active: "Registrando", idle: "Registrando (inactivo)", locked: "Equipo bloqueado",
  paused: "En pausa", excluded: "Ventana excluida",
};

function meetingName(app) {
  const known = { teams: "Teams", zoom: "Zoom", webex: "Webex", skype: "Skype", slack: "Slack" };
  for (const [k, v] of Object.entries(known)) if (app.includes(k)) return v;
  return app.replace(/\.exe$/, "");
}

function ago(ts, now) {
  if (!ts) return "—";
  const s = Math.max(0, Math.round((now - ts) / 1000));
  if (s < 60) return `hace ${s} s`;
  if (s < 3600) return `hace ${Math.round(s / 60)} min`;
  return `hace ${duration(now - ts)} (${hhmm(ts)})`;
}

function fillList(id, rows) {
  const dl = document.getElementById(id);
  dl.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
}

function setState(id, text, tone) {
  const node = document.getElementById(id);
  node.textContent = text;
  node.className = `big ${tone}`;
}

function setBar(id, done, pending) {
  const total = done + pending;
  const pct = total ? Math.round((100 * done) / total) : 100;
  const bar = document.getElementById(id);
  bar.style.width = `${pct}%`;
  bar.className = `bar ${pending ? "busy" : "idle"}`;
}

async function refresh() {
  let body;
  try {
    ({ body } = await api("/api/processing", { background: true }));
  } catch (e) {
    document.getElementById("updated").textContent = `Sin conexión: ${e.message}`;
    return;
  }
  const now = body.now;
  document.getElementById("updated").textContent = `Última actualización: ${hhmmss(now)}`;

  const c = body.collector;
  setState("collector-state",
    c.active ? STATE_TEXT[c.state] || "Activo" : "Sin actividad reciente",
    c.active && c.state !== "paused" ? "ok" : "warn");
  const activeMeetings = c.active_meetings || [];
  const meetingText = activeMeetings.length
    ? activeMeetings.map((m) => `${m.service || meetingName(m.app)} (desde ${m.start_time})`).join(", ")
    : "ninguna";
  fillList("collector-list", [
    ["Última actividad registrada", ago(c.last_activity, now)],
    ["Reunión activa", meetingText],
  ]);

  const a = body.audio;
  if (!a.enabled) {
    setState("audio-state", "Desactivado", "muted");
  } else if (a.pending_chunks) {
    setState("audio-state",
      `${a.pending_chunks} trozo${a.pending_chunks === 1 ? "" : "s"} pendiente${a.pending_chunks === 1 ? "" : "s"}` +
      ` · ${duration(a.pending_seconds * 1000)} de audio`, "busy");
  } else {
    setState("audio-state", "Al día", "ok");
  }
  const audioBar = document.getElementById("audio-bar");  // no known total: just busy / idle
  audioBar.style.width = "100%";
  audioBar.className = `bar ${a.pending_chunks ? "busy pulse" : "idle"}`;
  const mic = a.mic_mode === "off" ? "desactivado"
    : a.mic_mode === "always" ? "siempre"
    : a.meeting_app ? `abierto: reunión en curso (${meetingName(a.meeting_app)})`
    : "cerrado: sin reunión (solo se abre en reuniones)";
  fillList("audio-list", [
    ["Fuentes", a.sources.join(", ") || "ninguna"],
    ["Micrófono", mic],
    ["Transcriptor", a.worker_running ? `trabajando (modelo ${a.model}, ${a.threads} hilos)` : "en reposo"],
    ["Tiempo estimado para ponerse al día", a.pending_chunks ? `≈ ${duration(a.eta_seconds * 1000)}` : "—"],
    ["Trozo pendiente más antiguo", ago(a.oldest_pending_ts, now)],
    ["Transcrito en la última hora",
      `${a.segments_last_hour} segmento${a.segments_last_hour === 1 ? "" : "s"} · ${duration(a.speech_seconds_last_hour * 1000)} de voz`],
    ["Último audio transcrito", ago(a.last_ts, now)],
    ["Resultados esperando a guardarse", String(a.awaiting_ingest)],
  ]);

  const o = body.ocr;
  const n = (k) => o.counts[k] || 0;
  if (!o.enabled) setState("ocr-state", "Desactivado", "muted");
  else if (n("pending")) setState("ocr-state", `${n("pending")} capturas pendientes`, "busy");
  else setState("ocr-state", "Al día", "ok");
  setBar("ocr-bar", n("done") + n("same"), n("pending"));
  fillList("ocr-list", [
    ["Procesadas en la última hora", String(o.last_hour)],
    ["Con texto guardado", String(n("done"))],
    ["Repetidas (texto no guardado)", String(n("same"))],
    ["Pendiente más antigua", ago(o.oldest_pending_ts, now)],
    ["Última procesada", ago(o.last_ts, now)],
    ["Con error / imagen ya borrada", `${n("error")} / ${n("missing")}`],
    ["Anteriores al OCR", String(n("none"))],
  ]);

  const h = body.daemon;
  if (h) {
    if (!h.known) setState("daemon-state", "Sin señal", "warn");
    else if (h.stale) setState("daemon-state", "Sin latido reciente", "warn");
    else setState("daemon-state", "En marcha", "ok");
    document
      .getElementById("daemon-lines")
      .replaceChildren(...(h.lines || []).map((line) => el("li", { text: line })));
  }

  const s = body.speakers;
  if (s) {
    if (!s.enabled) setState("speakers-state", "Desactivado", "muted");
    else if (!s.model_present) setState("speakers-state", "Falta el modelo", "warn");
    else setState("speakers-state", "Activo", "ok");
    fillList("speakers-list", [
      ["Modelo", s.model || "—"],
      ["Modelo descargado", s.model_present ? "sí" : "no (memorylog speakers download-model)"],
      ["Voces registradas", String(s.speaker_count ?? 0)],
    ]);
  }

  const d = body.disk;
  if (d) {
    setState("disk-total", formatBytes(d.total_bytes), "muted");
    fillList("disk-list", [
      ["Base de datos (SQLite + WAL)", formatBytes(d.db_bytes)],
      ["Capturas de pantalla", formatBytes(d.screenshots_bytes)],
      ["Cola de audio pendiente", formatBytes(d.audio_spool_bytes)],
      ["Archivo de audio (WAV)", formatBytes(d.audio_archive_bytes)],
      ["Clips de vista previa (voces)", formatBytes(d.voice_clips_bytes || 0)],
      ["Modelos locales (Whisper / voces)", formatBytes(d.models_bytes)],
    ]);
  }
}

let pollTimer = null;

function startPolling() {
  if (pollTimer !== null) return;
  pollTimer = setInterval(() => {
    if (!document.hidden) refresh();
  }, 5000);
}

function stopPolling() {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopPolling();
  } else {
    refresh();
    startPolling();
  }
});

if (!document.hidden) {
  refresh();
  startPolling();
}
