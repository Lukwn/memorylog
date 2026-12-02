from conftest import T0, FakeGrabber, noise_image
from PIL import ImageDraw

from memorylog.collector.phash import from_hex, hamming, phash, to_hex
from memorylog.collector.probe import Rect
from memorylog.collector.screenshots import (
    ScreenshotWriter,
    capture_monitors,
    pick_monitor,
    resize,
)
from memorylog.config import ScreenshotConfig


def test_phash_identical_similar_different():
    a = noise_image(1)
    b = noise_image(1)
    draw = ImageDraw.Draw(b)
    draw.rectangle((10, 10, 30, 20), fill=(255, 255, 255))  # small cursor-like change
    c = noise_image(2)
    assert hamming(phash(a), phash(a.copy())) == 0
    assert hamming(phash(a), phash(b)) <= 6
    assert hamming(phash(a), phash(c)) > 6
    assert from_hex(to_hex(phash(a))) == phash(a)


def test_phash_is_resolution_independent():
    a = noise_image(3, (1600, 1200))
    assert hamming(phash(a), phash(resize(a, 640))) <= 2


def test_writer_skips_duplicates_per_monitor(store, tmp_path):
    cfg = ScreenshotConfig(max_width=640)
    w = ScreenshotWriter(store, tmp_path, cfg)
    img = noise_image(1)
    assert w.save(img, 1, T0, None) is not None
    assert w.save(img, 1, T0 + 30_000, None) is None  # duplicate
    assert w.save(img, 2, T0 + 30_000, None) is not None  # other monitor
    other = w.save(noise_image(9), 1, T0 + 60_000, None)
    assert other is not None and other.suffix == ".jpg"
    from PIL import Image

    with Image.open(other) as saved:
        assert saved.width == 640


def test_writer_resumes_last_hash_from_db(store, tmp_path):
    cfg = ScreenshotConfig()
    ScreenshotWriter(store, tmp_path, cfg).save(noise_image(1), 1, T0, None)
    fresh = ScreenshotWriter(store, tmp_path, cfg)
    assert fresh.save(noise_image(1), 1, T0 + 30_000, None) is None


def test_failing_monitor_does_not_stop_others(store, tmp_path):
    grabber = FakeGrabber()
    grabber.fail_monitors = {1}
    w = ScreenshotWriter(store, tmp_path, ScreenshotConfig())
    assert capture_monitors(grabber, w, [1, 2], T0, None, lambda: True) == 1


def test_pick_monitor():
    rects = [Rect(0, 0, 1920, 1080), Rect(1920, 147, 1920, 1080)]
    assert pick_monitor(rects, Rect(1920, 147, 1920, 1080)) == 2
    assert pick_monitor(rects, None) == 1
    assert pick_monitor([], Rect(0, 0, 1920, 1080)) == 0
    # Slightly shifted rect (e.g. mixed DPI) falls back to largest intersection
    assert pick_monitor(rects, Rect(1930, 150, 1900, 1060)) == 2
