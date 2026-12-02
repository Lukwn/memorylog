import logging
import sqlite3

import pytest
from conftest import MIN, T0, noise_image

from memorylog.config import OcrConfig, TimelineConfig
from memorylog.db.schema import MIGRATIONS, SCHEMA_VERSION, connect, migrate
from memorylog.mcp_server import Tools
from memorylog.ocr.worker import OcrWorker, normalise, similarity

PAGE_A = "Informe trimestral\nVentas 12.500 €\nReunión jueves 10:00\n15:01"
PAGE_A_CLOCK = "Informe trimestral\nVentas 12.500 €\nReunión jueves 10:00\n15:02"
PAGE_B = "Correo entrante\nAsunto: presupuesto campaña\nDe: Laura"


class FakeOcr:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def recognize(self, image_bytes):
        self.calls += 1
        text = self.texts.pop(0)
        if isinstance(text, Exception):
            raise text
        return text


def add_shot(store, root, ts, name, pending=True, monitor=1):
    rel = f"screenshots/2026-09-30/{name}.jpg"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    noise_image(1).save(root / rel, "JPEG")
    return store.add_screenshot(ts, monitor, rel, "0" * 16, None, ocr_pending=pending)


def states(store):
    conn = sqlite3.connect(store.db_path)
    rows = conn.execute("SELECT id, ocr_state, ocr_text FROM screenshots ORDER BY id").fetchall()
    conn.close()
    return rows


def test_normalise_and_similarity():
    assert normalise("  a   b \n\n c ", 100) == "a b\nc"
    assert normalise("x" * 50, 10) == "x" * 10
    assert similarity(PAGE_A, PAGE_A_CLOCK) >= 0.6
    assert similarity(PAGE_A, PAGE_B) == 0


def test_normalise_filters_symbol_noise_but_keeps_short_tokens():
    noisy = "Informe\n|\n•\n--\n...\n×\n[]\nOK\nSí\nNo\n42\n5€\nVentas 12.500 €"
    assert normalise(noisy, 500) == "Informe\nOK\nSí\nNo\n42\n5€\nVentas 12.500 €"


def test_bgra_direct_path_for_in_memory_and_fallback_files(store, tmp_path):
    from PIL import Image

    from memorylog.ocr.worker import image_to_bgra

    # Verify raw BGRA byte order from RGB input
    rgb = Image.new("RGB", (2, 1), (10, 20, 30))
    w, h, raw = image_to_bgra(rgb)
    assert (w, h) == (2, 1) and len(raw) == 8 and list(raw[:4]) == [30, 20, 10, 255]

    class BgraRecordingOcr:
        def __init__(self):
            self.frames = []

        def recognize(self, image_bytes):
            raise AssertionError("legacy BMP recognize() should not be called")

        def recognize_bgra(self, width, height, bgra):
            self.frames.append((width, height, len(bgra)))
            return f"pantalla {len(self.frames)}\nlínea única {len(self.frames)}"

    engine = BgraRecordingOcr()
    worker = OcrWorker(store, tmp_path, OcrConfig(), lambda: engine)
    s1 = add_shot(store, tmp_path, T0, "mem")
    add_shot(store, tmp_path, T0 + MIN, "disk")
    worker.submit(s1, 1, noise_image(1, (1920, 1080)))
    assert worker.run_once() == 2
    assert engine.frames == [
        (1920, 1080, 1920 * 1080 * 4),
        (2560, 1920, 2560 * 1920 * 4),
    ]
    assert [state for _, state, _ in states(store)] == ["done", "done"]


def test_worker_states_and_dedup(store, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    root = tmp_path
    old = add_shot(store, root, T0, "old", pending=False)
    a = add_shot(store, root, T0 + MIN, "a")
    a2 = add_shot(store, root, T0 + 2 * MIN, "a2")
    b = add_shot(store, root, T0 + 3 * MIN, "b")
    gone = add_shot(store, root, T0 + 4 * MIN, "gone")
    (root / "screenshots/2026-09-30/gone.jpg").unlink()
    bad = add_shot(store, root, T0 + 5 * MIN, "bad")
    engine = FakeOcr([PAGE_A, PAGE_A_CLOCK, PAGE_B, RuntimeError("boom")])
    worker = OcrWorker(store, root, OcrConfig(similarity=0.6), lambda: engine)

    assert worker.run_once() == 5
    result = {i: (s, t) for i, s, t in states(store)}
    assert result[old] == ("none", None)
    assert result[a] == ("done", PAGE_A)
    assert result[a2] == ("same", None)
    assert result[b] == ("done", PAGE_B)
    assert result[gone][0] == "missing"
    assert result[bad][0] == "error"
    assert worker.run_once() == 0 and engine.calls == 4
    assert "presupuesto" not in caplog.text and "Ventas" not in caplog.text


class SizeRecordingOcr:
    def __init__(self):
        self.sizes = []

    def recognize(self, image_bytes):
        import io

        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            self.sizes.append(img.size)
        return f"texto {len(self.sizes)}\nlínea única {len(self.sizes)}"


def test_full_resolution_image_is_preferred(store, tmp_path):
    engine = SizeRecordingOcr()
    worker = OcrWorker(store, tmp_path, OcrConfig(), lambda: engine)
    shot = add_shot(store, tmp_path, T0, "a")  # stored file: 800x600
    worker.submit(shot, 1, noise_image(1, (1920, 1080)))
    assert worker.run_once() == 1
    assert engine.sizes == [(1920, 1080)]  # the in-memory original, not the stored file
    assert states(store)[0][1] == "done"


def test_file_fallback_is_upscaled(store, tmp_path):
    engine = SizeRecordingOcr()
    worker = OcrWorker(store, tmp_path, OcrConfig(), lambda: engine)
    add_shot(store, tmp_path, T0, "a")  # 800x600 file, nothing submitted (e.g. after restart)
    worker.run_once()
    assert engine.sizes == [(2560, 1920)]


def test_queue_overflow_falls_back_to_file_and_no_double_ocr(store, tmp_path):
    from memorylog.ocr.worker import _QUEUE_SIZE

    engine = SizeRecordingOcr()
    worker = OcrWorker(store, tmp_path, OcrConfig(), lambda: engine)
    total = _QUEUE_SIZE + 2
    ids = [add_shot(store, tmp_path, T0 + i * MIN, f"s{i}") for i in range(total)]
    for i in ids:
        worker.submit(i, 1, noise_image(i, (1920, 1080)))
    assert worker.run_once() == total
    assert sorted(engine.sizes).count((1920, 1080)) == _QUEUE_SIZE
    assert sorted(engine.sizes).count((2560, 1920)) == 2
    assert all(state == "done" for _, state, _ in states(store))
    worker.submit(ids[0], 1, noise_image(0, (1920, 1080)))  # already done: ignored
    assert worker.run_once() == 0


def test_alt_tab_lru_dedup_marks_repeated_screens_same(store, tmp_path):
    pages = [f"Ventana {k}\nContenido único {k}\nDetalle {k}" for k in range(8)]
    # A -> B -> A -> B -> C should mark the repeated A and B as 'same'
    seq = [pages[0], pages[1], pages[0], pages[1], pages[2]]
    ids = [add_shot(store, tmp_path, T0 + i * MIN, f"tab{i}") for i in range(len(seq))]
    worker = OcrWorker(store, tmp_path, OcrConfig(similarity=0.8), lambda: FakeOcr(seq))
    assert worker.run_once() == len(seq)
    result = {i: s for i, s, _ in states(store)}
    assert [result[i] for i in ids] == ["done", "done", "same", "same", "done"]

    # Fill past LRU capacity (6) so the oldest non-refreshed page gets evicted
    more = [pages[3], pages[4], pages[5], pages[6], pages[7], pages[0]]
    more_ids = [
        add_shot(store, tmp_path, T0 + (len(seq) + i) * MIN, f"more{i}") for i in range(len(more))
    ]
    worker._engine = FakeOcr(more)
    assert worker.run_once() == len(more)
    result = {i: s for i, s, _ in states(store)}
    assert result[more_ids[-1]] == "done"  # pages[0] was evicted after 6 newer unique pages


def test_submit_wakes_wait_immediately(store, tmp_path):
    import threading
    import time

    worker = OcrWorker(store, tmp_path, OcrConfig(), lambda: FakeOcr([]))
    woke = threading.Event()

    def waiter():
        if worker.wait(5.0):
            woke.set()

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    worker.submit(1, 1, noise_image(1, (64, 64)))
    t.join(timeout=2.0)
    assert woke.is_set() and (time.monotonic() - t0) < 1.0


def test_worker_close_releases_engine(store, tmp_path):
    closed = []

    class ClosingOcr(FakeOcr):
        def close(self):
            closed.append(True)

    add_shot(store, tmp_path, T0, "a")
    worker = OcrWorker(store, tmp_path, OcrConfig(), lambda: ClosingOcr([PAGE_A]))
    assert worker.run_once() == 1
    worker.close()
    worker.close()  # idempotent
    assert closed == [True]


def test_missing_ocr_engine_stops_quietly(store, tmp_path, caplog):
    calls = []

    def no_engine():
        calls.append(1)
        raise RuntimeError("OCR language not available")

    add_shot(store, tmp_path, T0, "a")
    worker = OcrWorker(store, tmp_path, OcrConfig(), no_engine)
    assert worker.run_once() == 0
    assert worker.run_once() == 0  # no retry loop
    assert len(calls) == 1
    assert states(store)[0][1] == "pending"  # kept for a later run with OCR available
    assert caplog.text.count("ocr engine unavailable") == 1


def test_ocr_text_is_searchable_and_listed(store, tmp_path):
    root = tmp_path
    add_shot(store, root, T0, "a")
    add_shot(store, root, T0 + MIN, "b")
    OcrWorker(store, root, OcrConfig(), lambda: FakeOcr([PAGE_A, PAGE_B])).run_once()
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig())
    found = tools.search("presupuesto")
    assert "🖼" in found and "[presupuesto]" in found
    text = tools.get_screen_text("2026-09-30")
    assert text.splitlines()[0] == "2 capturas con texto"
    assert "09:00:00 #1 m1 ?: Informe trimestral ⏎ Ventas 12.500 €" in text
    assert tools.search("presupuesto campaña") != "Sin resultados."


def test_get_screen_text_reports_pending(store, tmp_path):
    add_shot(store, tmp_path, T0, "a")
    tools = Tools(db_path=store.db_path, cfg=TimelineConfig())
    assert "1 capturas aún sin procesar" in tools.get_screen_text("2026-09-30")


def test_migration_v2_to_v3_marks_existing_screenshots_none(tmp_path):
    db = tmp_path / "v2.db"
    conn = connect(db)
    conn.executescript("BEGIN;" + MIGRATIONS[1] + MIGRATIONS[2] + "PRAGMA user_version=2; COMMIT;")
    conn.execute(
        "INSERT INTO screenshots (ts, monitor, file_path, phash) VALUES (1, 1, 'x.jpg', 'ab')"
    )
    conn.commit()
    assert migrate(conn) == SCHEMA_VERSION
    assert conn.execute("SELECT ocr_state FROM screenshots").fetchone()[0] == "none"
    conn.close()


@pytest.mark.ocr
def test_windows_ocr_reads_rendered_text():
    pytest.importorskip("winrt.windows.media.ocr")
    import io

    from PIL import Image, ImageDraw, ImageFont

    from memorylog.ocr.engine import WindowsOcr, available_languages

    if not available_languages():
        pytest.skip("sin idiomas de OCR instalados")
    img = Image.new("RGB", (900, 120), "white")
    ImageDraw.Draw(img).text(
        (10, 30),
        "Presupuesto del proyecto 2026",
        fill="black",
        font=ImageFont.truetype("arial.ttf", 40),
    )
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    engine = WindowsOcr()
    try:
        assert "Presupuesto del proyecto 2026" in engine.recognize(buf.getvalue())
    finally:
        engine.close()
