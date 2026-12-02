import pytest

from memorylog.collector.hotkey import MOD_ALT, MOD_CONTROL, MOD_SHIFT, parse_hotkey


def test_parse_hotkey():
    assert parse_hotkey("ctrl+alt+shift+p") == (MOD_CONTROL | MOD_ALT | MOD_SHIFT, ord("P"))
    assert parse_hotkey("Ctrl + F9") == (MOD_CONTROL, 0x78)


@pytest.mark.parametrize("spec", ["", "p", "ctrl+", "hyper+p", "ctrl+ñ"])
def test_parse_hotkey_rejects(spec):
    with pytest.raises(ValueError):
        parse_hotkey(spec)
