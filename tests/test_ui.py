import json
import os
import re
import time
from pathlib import Path

import pytest
from conftest import MIN, T0, noise_image
from fastapi.testclient import TestClient
from pydantic import ValidationError

from memorylog.config import DEFAULT_CONFIG_TOML, load_settings
from memorylog.db.store import Store
from memorylog.models import Activity
from memorylog.ui import launcher, security, settings_io
from memorylog.ui import server as ui_server
from memorylog.ui.security import COOKIE

TOKEN, CSRF = "tok-123", "csrf-456"


@pytest.fixture
def env(tmp_path):
    config = tmp_path / "config.toml"
    data = tmp_path / "data"
    config.write_text(
        DEFAULT_CONFIG_TOML.replace(
            '# data_dir = "D:/memorylog"', f"data_dir = '{data.as_posix()}'"
        ),
        encoding="utf-8",
    )
    settings = load_settings(config, create=False)
    settings.paths.ensure()
    store = Store(settings.paths.db)
    s = store.open_session(T0, Activity("active", "code.exe", None, "store.py - memorylog"))
    store.close_session(s, T0 + 10 * MIN)
    rel = "screenshots/2026-09-30/090500_m1.jpg"
    (data / rel).parent.mkdir(parents=True, exist_ok=True)
    noise_image(1).save(data / rel, "JPEG")
    shot = store.add_screenshot(T0 + 5 * MIN, 1, rel, "0" * 16, s, ocr_pending=True)
    store.set_ocr_result(shot, "done", "Presupuesto de la campaña")
    store.add_audio_segments(
        "k",
        "system",
        "ms-teams.exe",
        "es",
        [(T0 + 4 * MIN, T0 + 6 * MIN, "hablamos del plan", 0.9)],
    )
    store.close()
    app = ui_server.create_app(settings, config, TOKEN, CSRF, {"testserver"})
    client = TestClient(app, follow_redirects=False)
    return client, config, shot


def login(client):
    r = client.get("/day?t=" + TOKEN)
    assert r.status_code == 303 and r.headers["location"] == "/day"
    assert COOKIE in r.cookies
    return client


def test_requires_token(env):
    client, _, _ = env
    assert client.get("/day").status_code == 401
    assert client.get("/api/day?date=2026-09-30").status_code == 401
    assert client.get("/day?t=wrong").status_code == 401


def test_background_polling_does_not_reset_idle_timer(env, tmp_path):
    from memorylog.config import load_settings
    from memorylog.ui.security import IdleTracker

    _, config, _ = env
    idle = IdleTracker()
    app = ui_server.create_app(
        load_settings(config, create=False), config, TOKEN, CSRF, {"testserver"}, idle
    )
    client = login(TestClient(app, follow_redirects=False))
    idle.last -= 1000  # pretend it has been idle for a while
    client.get("/api/status", headers={"x-background": "1"})
    assert idle.idle_seconds() >= 999
    client.get("/api/status")
    assert idle.idle_seconds() < 5


def test_rejects_foreign_host(env):
    client, _, _ = env
    login(client)
    assert client.get("/day", headers={"host": "evil.example:80"}).status_code == 400


def test_pages_render_with_security_headers(env):
    client = login(env[0])
    for path in ("/day", "/week", "/meetings", "/search", "/status", "/settings"):
        r = client.get(path)
        assert r.status_code == 200
        assert 'name="csrf-token" content="csrf-456"' in r.text
        assert "script-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/static/day.js").status_code == 200
    assert client.get("/static/meetings.js").status_code == 200


def test_api_day_and_detail(env):
    client = login(env[0])
    day = client.get("/api/day?date=2026-09-30").json()
    assert day["blocks"][0]["process"] == "code.exe"
    assert day["audio"][0]["text"] == "hablamos del plan"
    assert len(day["shots"]) == 1
    detail = client.get(f"/api/detail?ts={T0 + 5 * MIN + 1000}").json()
    assert detail["session"]["title"] == "store.py - memorylog"
    assert detail["shot"]["ocr_text"] == "Presupuesto de la campaña"
    assert detail["shot"]["url"].startswith("/shot/")
    assert detail["audio"][0]["who"] == "ms-teams.exe"


def test_processing_status(env, monkeypatch):
    import numpy as np

    from memorylog.audio.spool import ChunkMeta, Spool, make_key

    client, config, _ = env
    login(client)
    settings = load_settings(config, create=False)
    spool = Spool(settings.paths.audio_spool)
    for i, secs in enumerate((30, 12)):
        start = T0 + i * 60_000
        meta = ChunkMeta(make_key("system", start), start, start + secs * 1000, "system", None)
        spool.write_chunk(meta, np.zeros(secs * 16000, dtype=np.float32))
    monkeypatch.setattr(ui_server, "worker_running", lambda: True)
    body = client.get("/api/processing").json()
    audio, ocr = body["audio"], body["ocr"]
    assert audio["pending_chunks"] == 2 and audio["pending_seconds"] == 42
    assert audio["oldest_pending_ts"] == T0 and audio["worker_running"] is True
    assert audio["eta_seconds"] == round(42 * ui_server.RTF_BY_THREADS[2])
    assert ocr["counts"] == {"done": 1}
    assert client.get("/status").status_code == 200


def test_day_includes_meetings_and_week_bins(env):
    client, config, _ = env
    login(client)
    settings = load_settings(config, create=False)
    store = Store(settings.paths.db)
    m = store.open_meeting(T0 + 2 * MIN, "Teams")
    store.touch_meeting(m, T0 + 8 * MIN, closed=True)
    store.close()
    day = client.get("/api/day?date=2026-09-30").json()
    assert len(day["meetings"]) == 1
    m_item = day["meetings"][0]
    assert m_item["id"] == m
    assert m_item["start"] == T0 + 2 * MIN and m_item["end"] == T0 + 8 * MIN
    assert m_item["app"] == "Teams" and m_item["open"] is False
    week = client.get("/api/week?start=2026-10-01").json()  # a Thursday
    assert week["monday"] == "2026-09-28" and len(week["days"]) == 7
    wed = week["days"][2]
    assert wed["date"] == "2026-09-30"
    assert wed["active_ms"] == 10 * MIN and wed["meetings"][0]["app"] == "Teams"
    assert [b[1] for b in wed["bins"]] == ["code.exe", "code.exe"]  # 09:00-09:10, 5-min bins
    assert client.get("/week").status_code == 200


def test_day_bins_pick_dominant_activity():
    from memorylog.models import SessionRow

    def s(a, b, state="active", proc=None):
        return SessionRow(0, T0 + a * 1000, T0 + b * 1000, state, proc, None, None, True)

    bins = ui_server.day_bins(
        [s(0, 200, proc="code.exe"), s(200, 300, proc="chrome.exe"), s(300, 600, "idle")],
        T0,
        300_000,
    )
    assert bins == [[0, "code.exe"], [1, "idle"]]


def test_shot_endpoint(env):
    client, _, shot = env
    login(client)
    r = client.get(f"/shot/{shot}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["cache-control"] == "private, max-age=3600"
    assert client.get("/shot/999").status_code == 404


def test_search(env):
    client = login(env[0])
    hits = client.get("/api/search?q=presupuesto").json()
    assert hits[0]["kind"] == "ocr" and "[Presupuesto]" in hits[0]["snippet"]
    assert client.get("/api/search?q=plan&kind=audio").json()[0]["who"] == "ms-teams.exe"
    assert client.get("/api/search?q=plan&kind=title").json() == []


def test_settings_roundtrip_keeps_comments(env):
    client, config, _ = env
    login(client)
    body = client.get("/api/settings").json()
    assert any(s["name"] == "audio" for s in body["sections"])
    payload = {"screenshots": {"interval_s": 45}, "exclusions": {"processes": ["KeePassXC.exe"]}}
    assert client.post("/api/settings", json=payload).status_code == 403  # no CSRF header
    r = client.post("/api/settings", json=payload, headers={"x-csrf-token": CSRF})
    assert r.status_code == 200 and r.json()["ok"]
    text = config.read_text(encoding="utf-8")
    assert "interval_s = 45" in text
    assert "# cada cuántos segundos se mira la ventana activa" in text  # comments survive
    assert load_settings(config, create=False).exclusions.processes == ["keepassxc.exe"]


def test_settings_invalid_value_leaves_file_untouched(env):
    client, config, _ = env
    login(client)
    before = config.read_text(encoding="utf-8")
    r = client.post(
        "/api/settings",
        json={"screenshots": {"interval_s": 0}},
        headers={"x-csrf-token": CSRF},
    )
    assert r.status_code == 422
    assert r.json()["errors"][0]["field"] == "screenshots.interval_s"
    r = client.post(
        "/api/settings", json={"storage": {"data_dir": "C:/x"}}, headers={"x-csrf-token": CSRF}
    )
    assert r.status_code == 422
    assert config.read_text(encoding="utf-8") == before


def _run_ui_capture(settings, config, monkeypatch):
    seen = {}

    def fake_run(self, sockets=None):
        seen["host"] = self.config.host
        seen["sock"] = sockets[0].getsockname()
        seen["state"] = json.loads((settings.paths.root / "ui.json").read_text(encoding="utf-8"))
        seen["app"] = self.config.app

    import uvicorn

    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    # Do not replace pytest's log handlers / excepthooks (or leave ui.log open in tmp).
    monkeypatch.setattr("memorylog.logging_setup.setup_logging", lambda *a, **k: None)
    monkeypatch.setattr("memorylog.logging_setup.install_excepthooks", lambda: None)
    assert ui_server.run_ui(settings, config, open_browser=False) == 0
    return seen


def test_run_ui_binds_only_loopback(env, monkeypatch, tmp_path):
    import socket

    _, config, _ = env
    settings = load_settings(config, create=False)
    with socket.socket() as busy:  # configured port taken -> falls back to a free port
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        settings.ui.port = taken
        seen = _run_ui_capture(settings, config, monkeypatch)
    assert seen["host"] == "127.0.0.1" and seen["sock"][0] == "127.0.0.1"
    port = seen["sock"][1]
    assert port != taken and seen["state"]["port"] == port
    assert seen["state"]["host"] == "memorylog.localhost"
    assert not (settings.paths.root / "ui.json").exists()

    # The token persists across restarts, so a long-lived browser cookie stays valid
    settings.ui.port = 0
    again = _run_ui_capture(settings, config, monkeypatch)
    assert again["state"]["token"] == seen["state"]["token"]
    assert (settings.paths.root / launcher.SECRET_FILE).read_text().strip() == (
        seen["state"]["token"]
    )


def test_ui_accepts_configured_host_name_and_sets_persistent_cookie(env):
    _, config, _ = env
    settings = load_settings(config, create=False)
    hosts = launcher.allowed_hosts(80, "memorylog.local")
    assert {"memorylog.local", "127.0.0.1", "localhost", "memorylog.local:80"} <= hosts
    assert launcher.allowed_hosts(8765, "") == {"127.0.0.1:8765", "localhost:8765"}
    app = ui_server.create_app(settings, config, TOKEN, CSRF, hosts)
    client = TestClient(app, base_url="http://memorylog.local", follow_redirects=False)
    r = client.get("/day?t=" + TOKEN)
    assert r.status_code == 303
    cookie = r.headers["set-cookie"].lower()
    assert f"max-age={security.COOKIE_MAX_AGE_S}" in cookie
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/day").status_code == 200
    assert client.get("/day", headers={"host": "memorylog.local:8080"}).status_code == 400
    assert client.get("/day", headers={"host": "evil.local"}).status_code == 400


def test_launcher_urls_and_csrf(monkeypatch):
    state = {"port": 80, "token": "tok", "host": "memorylog.local"}
    monkeypatch.setattr(launcher, "resolves_to_loopback", lambda name: True)
    assert launcher.url(state) == "http://memorylog.local/?t=tok"
    assert launcher.base_url({**state, "port": 8765}) == "http://memorylog.local:8765/"
    monkeypatch.setattr(launcher, "resolves_to_loopback", lambda name: False)
    assert launcher.url(state) == "http://127.0.0.1/?t=tok"
    monkeypatch.undo()
    assert launcher.is_localhost_name("Memorylog.LocalHost.")
    assert not launcher.is_localhost_name("memorylog.local")
    assert launcher.resolves_to_loopback("memorylog.localhost")  # no hosts entry needed
    assert launcher.base_url({"port": 5000, "token": "t"}) == "http://127.0.0.1:5000/"
    assert launcher.csrf_for("a") == launcher.csrf_for("a") != launcher.csrf_for("b")


def test_ui_config_host_name_validation():
    from memorylog.config import UiConfig

    assert UiConfig(host_name=" MemoryLog.Local. ").host_name == "memorylog.local"
    assert UiConfig(host_name="").host_name == ""
    for bad in ("a b", "localhost", "-x.local", "x..y", "http://x"):
        with pytest.raises(ValidationError):
            UiConfig(host_name=bad)


def test_ui_supervisor_keeps_ui_running_and_restarts_on_address_change(tmp_path):
    from memorylog.config import Settings, StorageConfig

    settings = Settings(storage=StorageConfig(data_dir=tmp_path))
    now = [0.0]
    starts, stops = [], []
    running = [False]

    def start(root, cfg):
        starts.append(root)
        if running[0]:
            return False
        running[0] = True
        return True

    def stop(root):
        stops.append(root)
        was, running[0] = running[0], False
        return was

    sup = launcher.UiSupervisor(
        tmp_path / "c.toml", check_s=30, retry_s=60, start=start, stop=stop, clock=lambda: now[0]
    )
    sup.tick(settings, force=True)
    assert running[0] and len(starts) == 1
    now[0] = 10
    sup.tick(settings)  # throttled by check_s
    assert len(starts) == 1
    running[0] = False  # UI died: restarted on the next check after retry_s
    now[0] = 40
    sup.tick(settings)
    assert not running[0]
    now[0] = 70
    sup.tick(settings)
    assert running[0] and len(starts) == 2

    new = settings.model_copy(deep=True)
    new.ui.port = 8765
    sup.apply(settings, new)  # address changed -> stop + immediate restart
    assert len(stops) == 1 and running[0]

    off = new.model_copy(deep=True)
    off.ui.always_on = False
    sup.apply(new, off)
    assert len(stops) == 2 and not running[0]
    sup.tick(off, force=True)
    assert not running[0]
    sup.shutdown(off)
    assert len(stops) == 2
    sup.shutdown(new)
    assert len(stops) == 3


# --- Pure / non-anyio unit tests (run cleanly even in restricted sandboxes) ---


def test_estimate_rtf_is_model_and_thread_aware():
    assert ui_server.estimate_rtf("small", 2) == ui_server.RTF_BY_THREADS[2]
    assert ui_server.estimate_rtf("large-v3-turbo", 6) == pytest.approx(0.89)
    assert ui_server.estimate_rtf("large-v3-turbo", 4) == pytest.approx(1.38)
    assert ui_server.estimate_rtf("medium", 8) == pytest.approx(0.98)
    # Linear interpolation for intermediate thread counts
    mid = ui_server.estimate_rtf("large-v3-turbo", 5)
    assert 0.89 < mid < 1.38
    # Higher thread counts clamp to max calibrated entry instead of falling back to 0.5
    assert ui_server.estimate_rtf("large-v3-turbo", 12) == pytest.approx(0.75)
    # Unknown model falls back to small curve
    assert ui_server.estimate_rtf("custom-unknown", 2) == ui_server.RTF_BY_THREADS[2]


def test_day_shots_metadata_and_has_ocr(tmp_path):
    db = tmp_path / "memorylog.db"
    store = Store(db)
    s = store.open_session(T0, Activity("active", "code.exe", None, "main.py"))
    store.close_session(s, T0 + 10 * MIN)
    s1 = store.add_screenshot(
        T0 + MIN, 1, "screenshots/2026-09-30/1.jpg", "0" * 16, s, ocr_pending=True
    )
    store.set_ocr_result(s1, "done", "Very long OCR text" * 500)
    s2 = store.add_screenshot(
        T0 + 2 * MIN, 1, "screenshots/2026-09-30/2.jpg", "0" * 16, s, ocr_pending=True
    )
    store.set_ocr_result(s2, "same", None)
    store.add_screenshot(T0 + 3 * MIN, 1, "screenshots/2026-09-30/3.jpg", "0" * 16, s)
    # Purged shot (NULL file_path) is excluded
    s4 = store.add_screenshot(T0 + 4 * MIN, 1, None, "0" * 16, s)
    assert s4 > 0
    store.close()

    shots = ui_server._day_shots(db, T0, T0 + 10 * MIN)
    assert len(shots) == 3
    assert [sh["ocr"] for sh in shots] == ["done", "same", "none"]
    assert [sh["has_ocr"] for sh in shots] == [True, True, False]
    assert all("ocr_text" not in sh for sh in shots)


def test_settings_labels_cover_all_editable_fields():
    from memorylog.config import Settings

    sections = settings_io.describe(Settings())
    missing = [
        f"{sec['name']}.{f['key']}"
        for sec in sections
        for f in sec["fields"]
        if f"{sec['name']}.{f['key']}" not in settings_io.LABELS
    ]
    assert missing == []


def test_settings_save_rejects_cleared_numeric_field(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")
    before = cfg.read_text(encoding="utf-8")
    with pytest.raises(ValidationError) as exc_info:
        settings_io.save(cfg, {"screenshots": {"interval_s": None}})
    assert exc_info.value.errors()[0]["loc"] == ("screenshots", "interval_s")
    assert cfg.read_text(encoding="utf-8") == before

    with pytest.raises(ValidationError) as exc_info2:
        settings_io.save(cfg, {"audio": {"min_confidence": ""}})
    assert exc_info2.value.errors()[0]["loc"] == ("audio", "min_confidence")
    assert cfg.read_text(encoding="utf-8") == before

    # Optional path field (export.dir) can still be cleared cleanly
    settings_io.save(cfg, {"export": {"dir": "C:/tmp/out"}})
    assert load_settings(cfg, create=False).export.dir == Path("C:/tmp/out")
    settings_io.save(cfg, {"export": {"dir": ""}})
    assert load_settings(cfg, create=False).export.dir is None


def test_settings_describe_file_handles_corrupt_config(tmp_path):
    cfg = tmp_path / "config.toml"
    # Invalid field value -> falls back with warning, and save() can repair it
    cfg.write_text("[screenshots]\ninterval_s = 0\n", encoding="utf-8")
    sections, warning = settings_io.describe_file(cfg)
    assert warning is not None and "interval_s" in warning
    ss_sec = next(s for s in sections if s["name"] == "screenshots")
    interval_field = next(f for f in ss_sec["fields"] if f["key"] == "interval_s")
    assert interval_field["value"] == 0
    repaired = settings_io.save(cfg, {"screenshots": {"interval_s": 25}})
    assert repaired.screenshots.interval_s == 25

    # Broken TOML syntax -> returns defaults + warning instead of crashing
    cfg.write_text("[screenshots\ninterval_s = ???\n", encoding="utf-8")
    sections2, warning2 = settings_io.describe_file(cfg)
    assert warning2 is not None and "TOML" in warning2
    assert any(s["name"] == "screenshots" for s in sections2)


def test_add_exclusion_roundtrip_and_dedup(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")

    s1, added1 = settings_io.add_exclusion(cfg, "WhatsApp.exe", "screen")
    assert added1 is True
    assert s1.exclusions.screen_processes == ["whatsapp.exe"]
    assert "# cada cuántos segundos se mira la ventana activa" in cfg.read_text(encoding="utf-8")

    # Case-insensitive dedup
    s2, added2 = settings_io.add_exclusion(cfg, "WHATSAPP.EXE", "screen")
    assert added2 is False
    assert s2.exclusions.screen_processes == ["whatsapp.exe"]

    s3, added3 = settings_io.add_exclusion(cfg, "KeePassXC.exe", "full")
    assert added3 is True
    assert s3.exclusions.processes == ["keepassxc.exe"]

    with pytest.raises(ValueError):
        settings_io.add_exclusion(cfg, "   ", "full")
    with pytest.raises(ValueError):
        settings_io.add_exclusion(cfg, "app.exe", "invalid")  # type: ignore[arg-type]


def test_launcher_pid_validation_and_starting_lock(tmp_path, monkeypatch):
    # Dead PID is rejected by live_state even if a port would be open
    (tmp_path / launcher.STATE_FILE).write_text(
        json.dumps({"pid": 999999, "port": 12345, "token": "tok"}), encoding="utf-8"
    )
    monkeypatch.setattr(launcher, "_pid_alive", lambda pid: False)
    assert launcher.live_state(tmp_path) is None

    # Atomic starting lock prevents concurrent launches and expires when stale
    assert launcher._acquire_starting(tmp_path, ttl_s=10.0) is True
    assert launcher._acquire_starting(tmp_path, ttl_s=10.0) is False
    lock_path = tmp_path / launcher.STARTING_FILE
    old = time.time() - 20.0
    os.utime(lock_path, (old, old))
    assert launcher._acquire_starting(tmp_path, ttl_s=10.0) is True

    # write_state clears the starting lock
    launcher.write_state(tmp_path, 45678, "abc")
    assert not lock_path.exists()
    launcher.clear_state(tmp_path)
    assert not (tmp_path / launcher.STATE_FILE).exists()


def test_security_apply_headers_sets_all_defences():
    from fastapi.responses import PlainTextResponse

    resp = security._apply_headers(PlainTextResponse("denied", status_code=401))
    assert resp.headers["content-security-policy"] == security.CSP
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert resp.headers["cache-control"] == "no-store"


def test_ui_assets_satisfy_csp_and_xss_rules():
    ui_dir = Path(ui_server.__file__).parent
    js_files = list((ui_dir / "static").glob("*.js"))
    html_files = list((ui_dir / "templates").glob("*.html"))
    assert any(p.name == "meetings.js" for p in js_files)
    assert any(p.name == "meetings.html" for p in html_files)
    for js in js_files:
        raw = js.read_text(encoding="utf-8")
        # Strip block and line comments so doc comments like "without innerHTML" don't trip checks.
        code = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)
        assert "innerHTML" not in code, f"innerHTML found in {js.name}"
        assert "outerHTML" not in code, f"outerHTML found in {js.name}"
        assert "insertAdjacentHTML" not in code, f"insertAdjacentHTML found in {js.name}"
        assert not re.search(r"\beval\s*\(", code), f"eval() found in {js.name}"
    for html in html_files:
        text = html.read_text(encoding="utf-8")
        assert not re.search(r"<script(?![^>]*\bsrc=)", text, re.I), (
            f"inline <script> found in {html.name}"
        )
        assert not re.search(r"\bstyle\s*=", text, re.I), f"inline style= found in {html.name}"
        assert not re.search(r"\bon[a-z]+\s*=", text, re.I), (
            f"inline event handler found in {html.name}"
        )


# --- HTTP / FastAPI integration tests ---


def test_security_headers_and_idle_on_unauthenticated_requests(env):
    from memorylog.ui.security import IdleTracker

    _, config, _ = env
    idle = IdleTracker()
    app = ui_server.create_app(
        load_settings(config, create=False), config, TOKEN, CSRF, {"testserver"}, idle
    )
    client = TestClient(app, follow_redirects=False)
    idle.last -= 1000

    # Bad host -> 400 with security headers, idle untouched
    r_host = client.get("/day", headers={"host": "evil.example:80"})
    assert r_host.status_code == 400
    assert r_host.headers["x-frame-options"] == "DENY"
    assert r_host.headers["content-security-policy"] == security.CSP
    assert idle.idle_seconds() >= 999

    # Missing cookie -> 401 with security headers, idle untouched
    r_unauth = client.get("/day")
    assert r_unauth.status_code == 401
    assert r_unauth.headers["x-content-type-options"] == "nosniff"
    assert r_unauth.headers["cache-control"] == "no-store"
    assert idle.idle_seconds() >= 999

    # Login redirect -> 303 with security headers
    r_login = client.get("/day?t=" + TOKEN)
    assert r_login.status_code == 303
    assert r_login.headers["cache-control"] == "no-store"
    assert r_login.headers["referrer-policy"] == "no-referrer"

    # Missing CSRF on POST -> 403 with security headers, idle untouched
    idle.last -= 1000
    r_csrf = client.post("/api/settings", json={})
    assert r_csrf.status_code == 403
    assert r_csrf.headers["content-security-policy"] == security.CSP
    assert idle.idle_seconds() >= 999


def test_settings_post_updates_live_app_settings(env, monkeypatch):
    client, _, _ = env
    login(client)
    monkeypatch.setattr(ui_server, "worker_running", lambda: False)

    before = client.get("/api/processing").json()
    assert before["audio"]["model"] == "small"
    assert before["audio"]["threads"] == 2
    assert before["ocr"]["enabled"] is True

    r = client.post(
        "/api/settings",
        json={"audio": {"model": "large-v3-turbo", "cpu_threads": 6}, "ocr": {"enabled": False}},
        headers={"x-csrf-token": CSRF},
    )
    assert r.status_code == 200 and r.json()["ok"] is True

    after = client.get("/api/processing").json()
    assert after["audio"]["model"] == "large-v3-turbo"
    assert after["audio"]["threads"] == 6
    assert after["ocr"]["enabled"] is False


def test_api_status_reports_paused_state(env):
    client, config, _ = env
    login(client)
    settings = load_settings(config, create=False)
    store = Store(settings.paths.db)
    from memorylog.timeutil import now_ms

    now = now_ms()
    store.open_session(now - 5_000, Activity("paused", None, None, None))
    store.close()
    body = client.get("/api/status").json()
    assert body["daemon_active"] is True
    assert body["state"] == "paused"


def test_malformed_query_params_return_400(env):
    client = login(env[0])
    assert client.get("/api/day?date=not-a-date").status_code == 400
    assert client.get("/api/week?start=not-a-date").status_code == 400
    assert client.get("/api/detail?ts=abc").status_code == 400
    assert client.get("/api/detail?ts=-5").status_code == 400
    assert client.get("/api/detail?ts=999999999999999999").status_code == 400
    assert client.get("/api/search?q=test&start=bad-date").status_code == 400
    assert client.get("/api/search?q=test&end=bad-date").status_code == 400
    r_bad_json = client.post(
        "/api/settings",
        content=b"{not-json",
        headers={"x-csrf-token": CSRF, "content-type": "application/json"},
    )
    assert r_bad_json.status_code == 400


def test_week_keeps_all_apps_without_truncating_to_5(env):
    client, config, _ = env
    login(client)
    settings = load_settings(config, create=False)
    store = Store(settings.paths.db)
    for i in range(7):
        sid = store.open_session(
            T0 + (20 + i) * MIN, Activity("active", f"app{i}.exe", None, f"win {i}")
        )
        store.close_session(sid, T0 + (21 + i) * MIN)
    store.close()
    week = client.get("/api/week?start=2026-09-30").json()
    wed = week["days"][2]
    assert len(wed["app_totals"]) >= 7


def test_quick_exclusion_endpoint(env):
    client, config, _ = env
    login(client)

    # Requires CSRF
    r_no_csrf = client.post(
        "/api/exclusions/quick", json={"process": "slack.exe", "mode": "screen"}
    )
    assert r_no_csrf.status_code == 403

    r1 = client.post(
        "/api/exclusions/quick",
        json={"process": "Slack.exe", "mode": "screen"},
        headers={"x-csrf-token": CSRF},
    )
    assert r1.status_code == 200
    assert r1.json() == {"ok": True, "added": True, "process": "slack.exe", "mode": "screen"}
    assert "slack.exe" in load_settings(config, create=False).exclusions.screen_processes

    # Idempotent second call
    r2 = client.post(
        "/api/exclusions/quick",
        json={"process": "slack.exe", "mode": "screen"},
        headers={"x-csrf-token": CSRF},
    )
    assert r2.status_code == 200 and r2.json()["added"] is False

    # Full exclusion
    r3 = client.post(
        "/api/exclusions/quick",
        json={"process": "KeePassXC.exe", "mode": "full"},
        headers={"x-csrf-token": CSRF},
    )
    assert r3.status_code == 200 and r3.json()["added"] is True
    assert "keepassxc.exe" in load_settings(config, create=False).exclusions.processes

    # Invalid inputs -> 400
    assert (
        client.post(
            "/api/exclusions/quick",
            json={"process": "", "mode": "full"},
            headers={"x-csrf-token": CSRF},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/exclusions/quick",
            json={"process": "a.exe", "mode": "bad"},
            headers={"x-csrf-token": CSRF},
        ).status_code
        == 400
    )


# --- Tier 2 pure / non-anyio tests ---


def _route_fn(app, path: str, method: str = "GET"):
    for route in app.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise KeyError((method, path))


def _run_coro(coro):
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("coroutine yielded unexpectedly")


def test_settings_descriptions_advanced_and_local_choices(tmp_path, monkeypatch):
    from memorylog.config import Settings

    cfg = tmp_path / "config.toml"
    data = tmp_path / "data"
    cfg.write_text(
        DEFAULT_CONFIG_TOML.replace(
            '# data_dir = "D:/memorylog"', f"data_dir = '{data.as_posix()}'"
        ),
        encoding="utf-8",
    )
    settings = load_settings(cfg, create=False)
    # Create a fake downloaded Whisper model
    m_dir = settings.paths.models / "large-v3-turbo"
    m_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("model.bin", "config.json", "tokenizer.json"):
        (m_dir / fname).write_bytes(b"ok")

    import memorylog.ocr.engine as ocr_engine

    monkeypatch.setattr(ocr_engine, "available_languages", lambda: ["es-ES", "en-US"])

    sections = settings_io.describe(settings)
    missing_desc = [
        f"{sec['name']}.{f['key']}"
        for sec in sections
        for f in sec["fields"]
        if not f["description"]
    ]
    assert missing_desc == []

    # Every Tier 2 config key has both a Spanish label and description
    for key in (
        "audio.battery_mode",
        "audio.battery_cpu_threads",
        "audio.cpu_affinity",
        "audio.max_spool_mb",
        "audio.worker_stall_s",
        "audio.echo_prefilter",
        "retention.ocr_text_days",
        "timeline.fold_micro_switches",
    ):
        assert key in settings_io.LABELS
        assert key in settings_io.DESCRIPTIONS

    audio_sec = next(s for s in sections if s["name"] == "audio")
    model_f = next(f for f in audio_sec["fields"] if f["key"] == "model")
    assert model_f["type"] == "choice"
    assert "large-v3-turbo" in model_f["choices"]
    assert "descargado" in model_f["choice_labels"]["large-v3-turbo"]
    assert any(f["advanced"] for f in audio_sec["fields"])
    assert any(not f["advanced"] for f in audio_sec["fields"])

    ocr_sec = next(s for s in sections if s["name"] == "ocr")
    lang_f = next(f for f in ocr_sec["fields"] if f["key"] == "language")
    assert lang_f["type"] == "choice"
    assert lang_f["choices"][:3] == ["auto", "es-ES", "en-US"]
    assert "instalado" in lang_f["choice_labels"]["es-ES"]

    # Sanity check against default Settings()
    assert len(settings_io.describe(Settings())) == len(settings_io.SECTIONS)


def test_disk_usage_breakdown(tmp_path):
    from memorylog.paths import DataPaths

    paths = DataPaths(tmp_path)
    paths.ensure()
    paths.db.write_bytes(b"a" * 1000)
    Path(f"{paths.db}-wal").write_bytes(b"b" * 250)
    (paths.screenshots / "2026-09-30").mkdir(parents=True, exist_ok=True)
    (paths.screenshots / "2026-09-30" / "1.jpg").write_bytes(b"c" * 400)
    (paths.audio_spool / "chunk.wav").write_bytes(b"d" * 300)
    paths.audio_archive.mkdir(parents=True, exist_ok=True)
    (paths.audio_archive / "old.wav").write_bytes(b"e" * 200)
    (paths.models / "small").mkdir(parents=True, exist_ok=True)
    (paths.models / "small" / "model.bin").write_bytes(b"f" * 500)

    usage = ui_server.disk_usage(paths)
    assert usage == {
        "db_bytes": 1250,
        "screenshots_bytes": 400,
        "audio_spool_bytes": 300,
        "audio_archive_bytes": 200,
        "voice_clips_bytes": 0,
        "models_bytes": 500,
        "total_bytes": 2650,
    }


def test_adjacent_and_monitor_shots_sync(tmp_path):
    db = tmp_path / "memorylog.db"
    store = Store(db)
    s = store.open_session(T0, Activity("active", "code.exe", None, "a.py"))
    store.close_session(s, T0 + 10 * MIN)
    s1 = store.add_screenshot(T0 + MIN, 1, "screenshots/1.jpg", "0" * 16, s)
    s2 = store.add_screenshot(T0 + 2 * MIN, 1, "screenshots/2a.jpg", "0" * 16, s)
    s2b = store.add_screenshot(T0 + 2 * MIN + 500, 2, "screenshots/2b.jpg", "0" * 16, s)
    s3 = store.add_screenshot(T0 + 3 * MIN, 1, "screenshots/3.jpg", "0" * 16, s)
    store.close()

    prev_id, next_id, monitors = ui_server._adjacent_and_monitor_shots(db, s2, T0 + 2 * MIN)
    assert prev_id == s1
    assert next_id == s2b
    assert [m["monitor"] for m in monitors] == [1, 2]
    assert [m["id"] for m in monitors] == [s2, s2b]

    prev3, next3, _ = ui_server._adjacent_and_monitor_shots(db, s3, T0 + 3 * MIN)
    assert prev3 == s2b and next3 is None


def test_search_grouping_filter_sort_and_pagination_sync(tmp_path):
    cfg = tmp_path / "config.toml"
    data = tmp_path / "data"
    cfg.write_text(
        DEFAULT_CONFIG_TOML.replace(
            '# data_dir = "D:/memorylog"', f"data_dir = '{data.as_posix()}'"
        ),
        encoding="utf-8",
    )
    settings = load_settings(cfg, create=False)
    settings.paths.ensure()
    store = Store(settings.paths.db)
    # Three consecutive near-identical title hits in code.exe + one in chrome.exe
    for i in range(3):
        sid = store.open_session(
            T0 + i * MIN, Activity("active", "code.exe", None, "presupuesto mensual")
        )
        store.close_session(sid, T0 + i * MIN + 30_000)
    sid_c = store.open_session(
        T0 + 30 * MIN, Activity("active", "chrome.exe", None, "presupuesto anual")
    )
    store.close_session(sid_c, T0 + 31 * MIN)
    store.close()

    app = ui_server.create_app(settings, cfg, TOKEN, CSRF, {"testserver"})
    search_fn = _route_fn(app, "/api/search")

    # Default returns grouped list (3 code.exe hits collapse into 1 ×3 group)
    res = search_fn(q="presupuesto")
    assert isinstance(res, list)
    assert len(res) == 2
    assert res[0]["who"] == "chrome.exe" and res[0]["count"] == 1
    assert res[1]["who"] == "code.exe" and res[1]["count"] == 3

    # App filter narrows to code.exe only
    filtered = search_fn(q="presupuesto", app="code", paged=1)
    assert filtered["raw_count"] == 3
    assert len(filtered["hits"]) == 1 and filtered["hits"][0]["count"] == 3

    # Pagination with limit=2 splits cleanly
    page1 = search_fn(q="presupuesto", limit=2, paged=1, grouped=0)
    assert page1["has_more"] is True and page1["next_after"] is not None
    assert len(page1["hits"]) == 2
    page2 = search_fn(q="presupuesto", limit=2, paged=1, grouped=0, after=page1["next_after"])
    assert len(page2["hits"]) == 2 and page2["has_more"] is False

    # Relevance sort accepted; invalid sort rejected with 400
    rel = search_fn(q="presupuesto", sort="relevance", paged=1)
    assert len(rel["hits"]) >= 1
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        search_fn(q="presupuesto", sort="bogus")
    assert exc.value.status_code == 400


def test_meetings_and_processing_endpoints_sync(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    data = tmp_path / "data"
    cfg.write_text(
        DEFAULT_CONFIG_TOML.replace(
            '# data_dir = "D:/memorylog"', f"data_dir = '{data.as_posix()}'"
        ),
        encoding="utf-8",
    )
    settings = load_settings(cfg, create=False)
    settings.paths.ensure()
    store = Store(settings.paths.db)
    s = store.open_session(T0, Activity("active", "ms-teams.exe", None, "Daily Standup"))
    store.close_session(s, T0 + 15 * MIN)
    rel = "screenshots/2026-09-30/090500_m1.jpg"
    (data / rel).parent.mkdir(parents=True, exist_ok=True)
    noise_image(1).save(data / rel, "JPEG")
    store.add_screenshot(T0 + 5 * MIN, 1, rel, "0" * 16, s)
    mid = store.open_meeting(T0 + 2 * MIN, "Teams")
    store.touch_meeting(mid, T0 + 12 * MIN, closed=True)
    open_mid = store.open_meeting(T0 + 20 * MIN, "Zoom")
    store.add_audio_segments(
        "k1",
        "mic",
        None,
        "es",
        [(T0 + 3 * MIN, T0 + 4 * MIN, "revisamos los hitos", 0.9)],
    )
    store.add_audio_segments(
        "k2",
        "system",
        "ms-teams.exe",
        "es",
        [(T0 + 5 * MIN, T0 + 6 * MIN, "todo en fecha", 0.92)],
    )
    store.close()

    monkeypatch.setattr(ui_server, "worker_running", lambda: False)
    app = ui_server.create_app(settings, cfg, TOKEN, CSRF, {"testserver"})

    list_fn = _route_fn(app, "/api/meetings")
    listed = list_fn()["meetings"]
    assert [m["id"] for m in listed] == [open_mid, mid]
    closed_item = next(m for m in listed if m["id"] == mid)
    assert closed_item["segment_count"] == 2

    det_fn = _route_fn(app, "/api/meetings/{meeting_id}")
    det = det_fn(meeting_id=mid)
    assert det["meeting"]["id"] == mid
    assert [t["speaker"] for t in det["transcript"]] == ["Tú", "ms-teams.exe"]
    assert len(det["shots"]) == 1

    # Processing endpoint includes active meeting from DB and disk breakdown
    proc = _route_fn(app, "/api/processing")()
    assert len(proc["collector"]["active_meetings"]) == 1
    assert proc["collector"]["active_meetings"][0]["id"] == open_mid
    assert proc["disk"]["db_bytes"] > 0
    assert proc["disk"]["total_bytes"] >= proc["disk"]["db_bytes"]

    # POST /api/meetings/{id}: works on v6 schema (or returns 409 on pre-v6)
    class _FakeReq:
        def __init__(self, payload):
            self._p = payload

        async def json(self):
            return self._p

    post_fn = _route_fn(app, "/api/meetings/{meeting_id}", "POST")
    # Ensure v6 columns exist to verify full update path cleanly
    import sqlite3

    conn = sqlite3.connect(settings.paths.db)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(meetings)").fetchall()}
    if "title" not in cols:
        conn.execute("ALTER TABLE meetings ADD COLUMN service TEXT")
        conn.execute("ALTER TABLE meetings ADD COLUMN title TEXT")
        conn.execute("ALTER TABLE meetings ADD COLUMN notes TEXT")
        conn.commit()
    conn.close()

    upd = _run_coro(post_fn(mid, _FakeReq({"title": "Daily Q4", "notes": "Revisar despliegue"})))
    assert upd["ok"] is True
    conn = sqlite3.connect(settings.paths.db)
    row = conn.execute("SELECT title, notes FROM meetings WHERE id = ?", (mid,)).fetchone()
    conn.close()
    assert row == ("Daily Q4", "Revisar despliegue")


# --- Tier 2 HTTP / FastAPI integration tests ---


def test_meetings_http_routes_and_csrf(env):
    client, config, _ = env
    login(client)
    settings = load_settings(config, create=False)
    store = Store(settings.paths.db)
    mid = store.open_meeting(T0 + 2 * MIN, "Teams")
    store.touch_meeting(mid, T0 + 8 * MIN, closed=True)
    store.close()

    assert client.get("/meetings").status_code == 200
    listed = client.get("/api/meetings").json()
    assert listed["meetings"][0]["id"] == mid
    det = client.get(f"/api/meetings/{mid}").json()
    assert det["meeting"]["app"] == "Teams"
    assert len(det["transcript"]) == 1

    # Missing CSRF rejected
    assert client.post(f"/api/meetings/{mid}", json={"title": "Sync"}).status_code == 403
    assert client.get("/api/meetings/99999").status_code == 404


def test_search_http_filters_and_pagination(env):
    client = login(env[0])
    r = client.get("/api/search?q=presupuesto&paged=1&sort=recent")
    assert r.status_code == 200
    body = r.json()
    assert len(body["hits"]) == 1 and body["has_more"] is False
    assert client.get("/api/search?q=presupuesto&sort=bad").status_code == 400


def test_processing_http_includes_disk_and_active_meeting(env, monkeypatch):
    client, config, _ = env
    login(client)
    settings = load_settings(config, create=False)
    store = Store(settings.paths.db)
    store.open_meeting(T0 + 20 * MIN, "Zoom")
    store.close()
    monkeypatch.setattr(ui_server, "worker_running", lambda: False)
    body = client.get("/api/processing").json()
    assert body["disk"]["total_bytes"] > 0
    assert body["collector"]["active_meetings"][0]["app"] == "Zoom"


def test_favicon_matches_tray_icon_and_needs_no_cookie(env):
    import io

    from PIL import Image

    from memorylog.collector.tray import make_icon

    client, _, _ = env
    ico = client.get("/favicon.ico")
    assert ico.status_code == 200 and ico.headers["content-type"] == "image/x-icon"
    assert ico.headers["cache-control"] == "public, max-age=86400"
    assert ico.headers["content-security-policy"] == security.CSP
    for state, (paused, meeting) in ui_server.ICON_STATES.items():
        r = client.get(f"/icon/{state}.png")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png"
        img = Image.open(io.BytesIO(r.content)).convert("RGBA")
        assert img.getpixel((6, 32)) == make_icon(paused, meeting=meeting).getpixel((6, 32))
    assert client.get("/icon/evil.png").status_code == 401  # only the known icons are public
    assert client.get("/static/app.css").status_code == 401
    assert client.get("/favicon.ico", headers={"host": "evil.example"}).status_code == 400
    login(client)
    assert client.get("/icon/evil.png").status_code == 404
    page = client.get("/day").text
    assert 'id="favicon"' in page and 'href="/icon/active.png"' in page
    assert client.get("/api/status").json()["meeting_active"] is False


def test_privacy_purge_preview_then_confirmed_apply(env):
    client, config, shot = env
    login(client)
    assert client.get("/privacy").status_code == 200
    body = {"pattern": "(?i)presupuesto"}
    # CSRF required like every POST.
    assert client.post("/api/privacy/purge", json=body).status_code == 403
    headers = {"x-csrf-token": CSRF}
    preview = client.post("/api/privacy/purge", json=body, headers=headers).json()
    assert preview["dry_run"] is True and preview["screenshots"] == 1
    assert preview["days"] == ["2026-09-30"]
    assert client.get(f"/shot/{shot}").status_code == 200  # nothing deleted yet

    # Applying needs the typed confirmation word.
    r = client.post("/api/privacy/purge", json={**body, "apply": True}, headers=headers)
    assert r.status_code == 400 and "BORRAR" in r.json()["detail"]
    r = client.post(
        "/api/privacy/purge", json={**body, "apply": True, "confirm": "BORRAR"}, headers=headers
    )
    assert r.status_code == 200 and r.json()["dry_run"] is False
    assert client.get(f"/shot/{shot}").status_code == 404
    r = client.post("/api/privacy/purge", json={"pattern": "("}, headers=headers)
    assert r.status_code == 400 and "Expresión regular" in r.json()["detail"]
    r = client.post("/api/privacy/purge", json={}, headers=headers)
    assert r.status_code == 400  # an unfiltered wipe is refused
