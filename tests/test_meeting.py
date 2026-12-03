import threading
import time

from conftest import T0, FakeGrabber, FakeProbe, fg

from memorylog.audio.capture import AudioPipeline, run_capture
from memorylog.audio.meeting import MeetingDetector
from memorylog.audio.spool import Spool
from memorylog.collector.daemon import Collector
from memorylog.config import AudioConfig
from memorylog.db.store import Store


def detector(users, titles=(), **cfg):
    state = {"users": list(users), "titles": list(titles)}
    d = MeetingDetector(
        AudioConfig(**cfg),
        mic_users=lambda: state["users"],
        window_titles=lambda browsers: state["titles"],
    )
    return d, state


def test_meeting_app_using_mic_is_a_meeting():
    d, _ = detector(["msteams_8wekyb3d8bbwe"])
    assert d.detect() == "msteams_8wekyb3d8bbwe"
    d, _ = detector(["zoom.exe"])
    assert d.detect() == "zoom.exe"


def test_other_apps_using_mic_are_not():
    d, _ = detector(["obs64.exe", "screenpipe-app.exe"])
    assert d.detect() is None


def test_browser_needs_a_meeting_title():
    d, state = detector(["chrome.exe"], titles=["YouTube - Google Chrome"])
    assert d.detect() is None
    state["titles"] = ["Meet - abc-defg-hij - Google Chrome"]
    assert d.detect() == "chrome.exe"
    state["titles"] = ["Chat | Microsoft Teams - Microsoft Edge"]
    assert d.detect() == "chrome.exe"


def test_grace_period_after_the_call():
    d, state = detector(["msteams_8wekyb3d8bbwe"], meeting_grace_s=20)
    assert d.update(T0).active
    state["users"] = []
    assert d.update(T0 + 15_000).active  # still within 20 s
    assert d.update(T0 + 21_000).active is False


def test_detector_errors_mean_no_meeting():
    def boom():
        raise OSError("registry")

    d = MeetingDetector(AudioConfig(), mic_users=boom, window_titles=lambda b: [])
    assert d.update(T0).active is False


def test_collector_allows_mic_only_in_meetings(settings):
    settings.paths.ensure()
    store = Store(settings.paths.db)
    d, state = detector([])
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    c = Collector(settings, store, probe, FakeGrabber, clock=lambda: T0, meetings=d)
    c.sample_once(T0)
    assert c.audio_allowed("system") and not c.audio_allowed("mic")
    state["users"] = ["msteams_8wekyb3d8bbwe"]
    c.sample_once(T0 + 2000)
    assert c.audio_allowed("mic")
    c.set_paused(True)
    assert not c.audio_allowed("mic") and not c.audio_allowed("system")
    store.close()


def test_collector_records_meetings(settings):
    import sqlite3

    from memorylog.config import TimelineConfig
    from memorylog.mcp_server import Tools

    settings.paths.ensure()
    store = Store(settings.paths.db)
    d, state = detector([], meeting_grace_s=20)
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    c = Collector(
        settings, store, probe, FakeGrabber, clock=lambda: T0, meetings=d, mic_gated=False
    )
    assert c.audio_allowed("mic")  # not gated: mic_mode = "always"
    c.sample_once(T0)
    state["users"] = ["msteams_8wekyb3d8bbwe"]
    for i in range(1, 30):  # call from T0+2s to T0+58s
        c.sample_once(T0 + i * 2000)
    state["users"] = []
    for i in range(30, 50):  # grace period runs out
        c.sample_once(T0 + i * 2000)
    conn = sqlite3.connect(store.db_path)
    rows = conn.execute("SELECT start_ts, end_ts, app, closed FROM meetings").fetchall()
    conn.close()
    assert rows == [(T0 + 2000, T0 + 58000, "Teams", 1)]  # ends at the last mic use
    text = Tools(db_path=store.db_path, cfg=TimelineConfig()).get_timeline("2026-09-30")
    assert "09:00–09:00 56s 📞 reunión (Teams)" in text and "Reuniones: 1 · 56s" in text
    store.close()


def test_meeting_closed_when_paused(settings):
    import sqlite3

    settings.paths.ensure()
    store = Store(settings.paths.db)
    d, state = detector(["zoom.exe"])
    probe = FakeProbe()
    probe.fg = fg("code.exe", "a.py")
    c = Collector(settings, store, probe, FakeGrabber, clock=lambda: T0 + 10_000, meetings=d)
    c.sample_once(T0)
    c.sample_once(T0 + 4000)
    c.set_paused(True)
    conn = sqlite3.connect(store.db_path)
    assert conn.execute("SELECT app, closed FROM meetings").fetchall() == [("Zoom", 1)]
    conn.close()
    store.close()


def test_run_capture_opens_mic_only_while_allowed(tmp_path):
    from test_audio_capture import FakeHost, SleepySource

    spool = Spool(tmp_path / "spool")
    meeting = {"on": False}
    sources = {"system": SleepySource([]), "mic": SleepySource([])}
    system = AudioPipeline("system", AudioConfig(), spool, None, lambda: True)
    mic = AudioPipeline("mic", AudioConfig(), spool, None, lambda: meeting["on"])
    stop = threading.Event()
    t = threading.Thread(
        target=run_capture,
        args=([system, mic], stop, lambda: FakeHost(sources), False),
        daemon=True,
    )
    t.start()
    time.sleep(0.4)
    assert system.opened and not mic.opened
    meeting["on"] = True
    time.sleep(0.6)
    assert system.opened and mic.opened
    meeting["on"] = False
    time.sleep(0.6)
    assert system.opened and not mic.opened  # system audio keeps flowing
    stop.set()
    t.join(5)


def test_browser_meeting_latches_across_tab_switches():
    d, state = detector(
        ["chrome.exe"], titles=["Meet - abc-defg-hij - Google Chrome"], meeting_grace_s=20
    )
    assert d.update(T0).active
    # User switches to another tab in the same browser window; Chrome still holds the mic.
    state["titles"] = ["Jira Board - Google Chrome"]
    assert d.update(T0 + 5_000).active
    assert d.update(T0 + 60_000).active  # well beyond 20 s grace: stayed latched!
    # Call ends -> browser releases the mic -> latch clears and grace expires.
    state["users"] = []
    assert d.update(T0 + 70_000).active  # inside 20 s grace
    # New non-meeting mic use in Chrome after releasing does NOT re-latch.
    state["users"] = ["chrome.exe"]
    assert d.detect() is None
    assert d.update(T0 + 95_000).active is False


def test_filter_alive_users_drops_crashed_ghost_apps():
    from memorylog.audio.meeting import filter_alive_users

    live_names = {"chrome.exe", "ms-teams.exe"}
    live_exes = {
        r"c:\program files\google\chrome\application\chrome.exe",
        r"c:\program files\windowsapps\msteams_24295.605_x64__8wekyb3d8bbwe\ms-teams.exe",
    }
    users = ["zoom.exe", "chrome.exe", "msteams_8wekyb3d8bbwe", "microsoft.skypeapp_kzf8qxf38zg5c"]
    assert filter_alive_users(users, live_names, live_exes) == [
        "chrome.exe",
        "msteams_8wekyb3d8bbwe",
    ]


def test_exe_from_session_id():
    from memorylog.audio.meeting import _exe_from_session_id

    teams_id = (
        r"{0.0.1.00000000}.{4b4a}|"
        r"\Device\HarddiskVolume3\Program Files\WindowsApps\MSTeams_26304\ms-teams.exe%b{0000}"
    )
    discord_id = r"{0.0.1.00000000}.{4b4a}|C:\Users\u\AppData\Local\Discord\Discord.exe%b{0000}"
    sys_id = r"{0.0.1.00000000}.{4b4a}|#%b{A9EF3FD9-4240-455E-A4D5-F2B3301887B2}"
    assert _exe_from_session_id(teams_id) == "ms-teams.exe"
    assert _exe_from_session_id(discord_id) == "discord.exe"
    assert _exe_from_session_id(sys_id) is None
    assert _exe_from_session_id(None) is None


def test_active_mic_users_merges_sources_and_survives_failures():
    from memorylog.audio.meeting import active_mic_users

    assert active_mic_users(
        wasapi_fn=lambda: ["ms-teams.exe", "Discord.exe"],
        registry_fn=lambda: ["discord.exe", "chrome.exe"],
    ) == ["ms-teams.exe", "discord.exe", "chrome.exe"]

    def boom():
        raise OSError("fail")

    assert active_mic_users(wasapi_fn=boom, registry_fn=lambda: ["zoom.exe"]) == ["zoom.exe"]
    assert active_mic_users(wasapi_fn=lambda: ["ms-teams.exe"], registry_fn=boom) == [
        "ms-teams.exe"
    ]


def test_ms_teams_exe_matches_meeting_detector_and_label():
    from memorylog.audio.meeting import meeting_label

    d, _ = detector(["ms-teams.exe"])
    assert d.detect() == "ms-teams.exe"
    assert meeting_label("ms-teams.exe") == "Teams"
