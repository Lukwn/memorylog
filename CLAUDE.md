# CLAUDE.md

memorylog: local Windows 11 activity logger (foreground window, screenshots + OCR,
system-audio transcripts) exposed to Claude through an MCP server (stdio), daily Markdown
files and an on-demand local web UI. No AI API calls, no network, no telemetry.

## Commands

```powershell
uv sync                                   # install deps into .venv
uv run pytest                             # tests (no real Win32/audio/model needed: fakes)
uv run ruff check; uv run ruff format     # lint / format
uv run memorylog daemon                   # collector + tray icon (blocks; Ctrl+C or tray "Salir")
uv run memorylog mcp [--cursor NAME]      # MCP server on stdio (default cursor: MEMORYLOG_CURSOR or 'claude')
uv run memorylog timeline [2026-09-30]    # print the compact timeline (--all for full day)
uv run memorylog export [--date D]        # regenerate one day's Markdown
uv run memorylog autostart on|off|status  # Startup-folder shortcut
uv run memorylog audio download-model     # the ONLY network call (asks for confirmation)
uv run memorylog audio status | benchmark FILE.wav [--model M --threads N --device cuda --compute-type float32]
uv run memorylog speakers status|list|check|enroll|rename|merge|delete|reidentify
uv run memorylog search download-model|index|status|query
uv run memorylog ui [--no-browser]        # web UI on 127.0.0.1 (port/token in <data>/ui.json)
uv run memorylog ui-hosts status|install|remove  # [ui] host_name -> 127.0.0.1 in the hosts file (UAC)
uv run memorylog ocr status               # OCR state counts and installed Windows OCR languages
uv run memorylog purge [--from D --to D --process P --pattern RX] [--apply] [--yes]  # privacy purge (always previews; --apply asks)
uv run memorylog db stats | vacuum        # DB/disk breakdown or VACUUM + PRAGMA optimize
uv run memorylog doctor                   # config, DB, OCR, audio, autostart & disk diagnostics
uv run memorylog mcp-config               # print ready-to-paste MCP snippets with distinct cursors
uv run python scripts/measure_idle.py --pid <PID> --seconds 600   # CPU/RAM of the daemon
```

`--config PATH` (before the subcommand) points to another config.toml; `[storage] data_dir`
inside it redirects all data. Use this for manual tests so real data is not touched (link
`<data_dir>/models/small` to the real model with a junction to avoid re-downloading).

If `uv sync` fails with "memorylog.exe is being used by another process", an MCP server
spawned by an open Claude session holds it. Register the MCP as
`.venv\Scripts\python.exe -m memorylog mcp`, or install deps with `uv pip install` + `uv lock`.

## Architecture

Four processes; SQLite DB in WAL mode:

- **Daemon** (`collector/app.py` DaemonApp + `collector/daemon.py` Collector): the ONLY
  writer of events. Threads: sampler (2 s), screenshots, OCR (`ocr/worker.py`, below-normal
  thread priority), maintenance (retention + optional `Store.prune_ocr_text()` + `Store.optimize()`
  daily, Markdown export), hotkey (Win32 `RegisterHotKey`), audio capture + supervisor
  (`audio/service.py`), config watcher (granular live reload every 10 s: hot-swaps
  exclusions/screenshots/timeline/export/retention in place, restarts audio/OCR/hotkey only
  when their section changes; invalid config is ignored and reported in the tray; `data_dir`
  changes need a restart; a missing/empty `config.toml` is NOT reloaded as defaults, so
  exclusions fail closed). Maintenance first runs 15 min after start; it also triggers
  incremental semantic indexing every `[semantic] auto_index_min` (below-normal thread, skipped
  on battery). Every watcher tick writes the `<data>/status.json` heartbeat (`health.py`), read
  by `get_status`, `doctor` and the UI status page. pystray owns the main thread. Ctrl+C is
  handled with `SetConsoleCtrlHandler`; Windows logoff/shutdown via a `WM_QUERYENDSESSION` /
  `WM_ENDSESSION` hook on pystray's message handlers; `DaemonApp.stop()` is idempotent.
  The audio supervisor restarts a dead capture thread, retries a failing worker with
  exponential backoff (tray notice after 3 failures) and counts chunks dropped by `max_spool_mb`.
- **Audio worker** (`audio/worker.py`, `memorylog audio-worker`): low-priority subprocess
  spawned by the daemon when the spool has chunks; loads faster-whisper from a local path
  extracts per-segment ONNX speaker embeddings (`audio/speakers.py`, pure-NumPy Kaldi 80-fbank +
  `onnxruntime`, splitting long multi-voice segments) for all system audio segments >=
  `min_segment_s`, writes `<key>.result.json` into the spool, never touches the DB, exits after
  `worker_idle_exit_s`. A chunk that fails `MAX_CHUNK_ATTEMPTS` times is quarantined; exit code
  3 = no model, 4 = model failed to load.
- **MCP server** (`mcp_server.py`, `mcp` 2.x `MCPServer`): opens the DB read-only
  (`mode=ro`), except for narrow validated writes (`advance_cursor`, `update_meeting_meta`,
  and `db/speakers.py` voice labeling/renaming). Exposes 18 tools (`get_timeline`,
  `get_audio_transcript`, `get_screen_text`, `get_screenshot_ocr`, `get_screenshot` [JPEG
  image content, <=1280 px], `get_meetings` [range or most recent], `get_meeting_transcript`
  [`speaker` filter],
  `update_meeting`, `get_speakers`, `get_unidentified_voices`,
  `label_speaker`, `rename_speaker`, `get_context`, `get_stats`, `get_status`, `get_pending`,
  `search` [kind all|title|audio|screen|ocr|meeting, `app` (case-insensitive substring, same
  in UI/CLI), `speaker`, `sort=recent|relevance`, `mode=keyword|semantic|hybrid`, `after`,
  quoted phrases], `mark_processed`). Invalid dates return a Spanish message
  (`timeutil.InvalidTimeError`) instead of a traceback. Clients start and kill it at will, so
  it must never host capture. Tolerates older, unmigrated v1–v8 DBs.
- **Web UI** (`ui/server.py`, FastAPI + Jinja2, vanilla JS/SVG in `ui/static`): with
  `[ui] always_on` (default) the daemon's `launcher.UiSupervisor` spawns it at start,
  respawns it if it dies (30 s check), restarts it when `port`/`host_name` change and stops
  it on exit; otherwise started on demand from the tray and exits when idle. Binds
  127.0.0.1:`port` (default 80, falls back to a free port) and accepts the Host
  `host_name` (default `memorylog.localhost`: loopback without admin; other names need the
  hosts file via `ui/hosts.py` / `memorylog ui-hosts`). Reads the DB; its writes are
  narrow and CSRF-protected: `config.toml` via `ui/settings_io.py` (tomlkit, validated,
  atomic), meeting `title`/`notes` via `update_meeting_meta()` (`db/queries.py`, also refreshes
  the meeting FTS row and drops its semantic vector), voice labeling (`db/speakers.py`), and
  the Privacy page's purge (`POST /api/privacy/purge`: dry-run by default, apply needs the
  word `BORRAR`, then rewrites affected Markdown with `export_md.refresh_exports`). Blocking
  work (VAD/ONNX, re-identification) runs in the threadpool; `/api/processing` caches disk
  usage, worker detection and meeting probing briefly. `ui/security.py`:
  URL token (persistent `<data>/ui_secret`; CSRF derived from it) -> 400-day HttpOnly
  SameSite=Strict cookie, Host check, CSRF header on POST, strict CSP
  (no inline scripts/styles attributes, no CDNs).

Window flow: `probe.py` (Win32) -> `sessionizer.classify` -> `Sessionizer.observe` -> `db/store.py`.
Screenshots: `screenshots.py` (mss -> resize -> pHash dedup -> JPEG, `ocr_state='pending'`)
-> `ocr/worker.py` (Windows.Media.Ocr via pywinrt; line-Jaccard dedup vs previous text of
the same monitor -> `same`; FTS kind `ocr`).
Audio flow: `capture.py` (pyaudiowpatch loopback, or Win11 per-process WASAPI loopback via
`process_loopback.py` when `loopback_mode` is include/exclude, float32) -> `resample.py` (16 kHz)
-> `chunker.py` (energy gate, cut at silence, <=30 s) -> `attribution.py` (pycaw peaks; drop
chunk if an excluded process sounded) -> `spool.py` (wav + json) -> worker -> `ingest.py`
(`hallucinations.py` filter, optional `clips.py` temporary preview WAVs + continuity) ->
`audio_segments` + FTS.
Reading/rendering: `db/queries.py` + `search_semantic.py` (ONNX text embeddings + hybrid RRF) ->
`timeline.py` (blocks + `♪` audio spans, compact Spanish text) -> MCP / `export_md.py`.

Data model (`db/schema.py`, migrations via `PRAGMA user_version`, currently 9):
`window_sessions` (state: active|idle|locked|paused|excluded; non-active rows have NULL
process/title), `screenshots` (`ocr_state`: none|pending|done|same|missing|error),
`audio_segments` (UNIQUE(chunk_key, start_ts), `fts_rowid` for O(1) echo FTS deletion; v7 adds
`speaker_id`, `speaker_confidence`, `speaker_manual`, `embedding` BLOB),
`speakers` / `speaker_samples` (v7: enrolled voice centroids + samples),
`semantic_embeddings` (v8: ONNX dense vectors for audio segments & meeting notes),
`meetings` (v4: detected calls, app name only; v6 adds `service`, user-editable `title`
and `notes` idempotently via `PRAGMA table_info`), `cursors` (`last_ts` for sessions,
`last_audio_id` for audio: transcription lags, so audio uses a contiguous id prefix),
`search_fts` (FTS5, kind = title|audio|ocr|meeting; v9 backfills meeting title/notes and adds
`ix_shots_session`). v5 adds hot-path partial/composite indexes;
connections set `PRAGMA cache_size=-16000` and `temp_store=MEMORY`; `Store.optimize()`
runs daily `PRAGMA optimize`, passive WAL checkpoint, and FTS5 optimize; `Store.purge()`
performs filtered dry-run/apply deletion across all tables, FTS, `semantic_embeddings`, and disk
files (including `voice_clips/`). Timestamps are INTEGER epoch milliseconds; users see local time.

## Rules

- **Privacy**: excluded windows persist nothing but an `excluded` session (no title, no
  image, no FTS). Screenshots re-check the foreground window after grabbing. Audio chunks
  during which an excluded process played are dropped before reaching disk. No audio is
  captured while paused or locked.
- **Logs never contain window titles, OCR or transcripts.** Log states, counters and
  `describe_error(exc)` (type + location, never the message). The worker sets the
  `faster_whisper` logger to WARNING. `logging_setup.PrivacyFilter` also strips formatted args
  and exception messages from third-party records; `install_excepthooks()` logs uncaught
  thread/process exceptions the same way. `MEMORYLOG_LOG_LEVEL` overrides the level.
- Only loopback interfaces (the UI binds 127.0.0.1), no network calls except the explicit,
  confirmed model downloads (`audio download-model`, `speakers download-model`,
  `search download-model`; HF telemetry disabled). Destructive CLI commands (`purge --apply`,
  `speakers merge|delete`) ask for confirmation unless `--yes`. UI JS must build DOM with
  textContent (no innerHTML with data).
- CI: `.github/workflows/ci.yml` (windows-latest: `uv sync --locked`, ruff check + format
  check, `pytest --cov`).
- A failing monitor/audio device/OCR/export must be logged and skipped; the daemon keeps running.
- Keep Win32/audio behind protocols (`WindowProbe`, `ScreenGrabber`, `AudioSource`,
  `PeakSampler`, transcriber callables) so logic stays testable with fakes.
- Don't use `faster_whisper.decode_audio` (incompatible with PyAV 19); pass numpy arrays.
- Code, identifiers and comments in English. README, CLI messages, tray menu and MCP
  output text in Spanish.
- No heavy dependencies without justifying them first (e.g. `imagehash` replaced by
  `collector/phash.py`; `silero-vad`/PyTorch avoided by using faster-whisper's ONNX VAD).
