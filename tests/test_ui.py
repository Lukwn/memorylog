import json

import pytest
from conftest import MIN, T0, noise_image
from fastapi.testclient import TestClient

from memorylog.config import DEFAULT_CONFIG_TOML, load_settings
from memorylog.db.store import Store
from memorylog.models import Activity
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
    for path in ("/day", "/search", "/settings"):
        r = client.get(path)
        assert r.status_code == 200
        assert 'name="csrf-token" content="csrf-456"' in r.text
        assert "script-src 'self'" in r.headers["content-security-policy"]
    assert client.get("/static/day.js").status_code == 200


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
    assert day["meetings"] == [
        {"start": T0 + 2 * MIN, "end": T0 + 8 * MIN, "app": "Teams", "open": False}
    ]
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


def test_run_ui_binds_only_loopback(env, monkeypatch, tmp_path):
    _, config, _ = env
    settings = load_settings(config, create=False)
    seen = {}

    def fake_run(self):
        seen["host"] = self.config.host
        seen["port"] = self.config.port
        state = json.loads((settings.paths.root / "ui.json").read_text(encoding="utf-8"))
        seen["state_port"] = state["port"]

    import uvicorn

    monkeypatch.setattr(uvicorn.Server, "run", fake_run)
    assert ui_server.run_ui(settings, config, open_browser=False) == 0
    assert seen["host"] == "127.0.0.1" and seen["port"] == seen["state_port"]
    assert not (settings.paths.root / "ui.json").exists()
