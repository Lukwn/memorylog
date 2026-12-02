import pytest
from pydantic import ValidationError

from memorylog.config import Settings, ensure_default_config, load_settings


def test_default_template_matches_defaults(tmp_path):
    path = tmp_path / "config.toml"
    assert ensure_default_config(path)
    loaded = load_settings(path)
    assert loaded.model_dump() == Settings().model_dump()


def test_values_from_file_and_normalisation(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[screenshots]\ninterval_s = 60\nmonitors = "all"\n'
        '[exclusions]\nprocesses = ["KeePassXC.exe"]\ntitle_patterns = ["(?i)banco"]\n',
        encoding="utf-8",
    )
    s = load_settings(path)
    assert s.screenshots.interval_s == 60
    assert s.screenshots.monitors == "all"
    assert s.exclusions.processes == ["keepassxc.exe"]
    assert s.collector.sample_interval_s == 2.0


@pytest.mark.parametrize(
    "body",
    [
        '[exclusions]\ntitle_patterns = ["(unclosed"]\n',
        '[screenshots]\nmonitors = "left"\n',
        "[collector]\nunknown_key = 1\n",
        '[hotkey]\npause = "p"\n',
        '[hotkey]\npause = "hyper+p"\n',
        '[hotkey]\npause = ""\n',
        '[hotkey]\npause = "ctrl+notakey"\n',
        '[audio]\nbattery_mode = "turbo"\n',
        '[audio]\ncpu_affinity = "gpu"\n',
        "[audio]\nmax_spool_mb = 10\n",
        "[audio]\nworker_stall_s = 10\n",
        "[retention]\nocr_text_days = -1\n",
    ],
)
def test_invalid_config_is_rejected(tmp_path, body):
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(path)


def test_valid_custom_hotkey_accepted(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[hotkey]\npause = "ctrl+alt+f12"\n', encoding="utf-8")
    assert load_settings(path).hotkey.pause == "ctrl+alt+f12"


def test_tier2_config_options(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[audio]\nbattery_mode = "pause"\nbattery_cpu_threads = 1\n'
        'cpu_affinity = "efficiency"\nmax_spool_mb = 250\nworker_stall_s = 180\n'
        "echo_prefilter = false\n"
        "[retention]\nocr_text_days = 90\n"
        "[timeline]\nfold_micro_switches = false\n",
        encoding="utf-8",
    )
    s = load_settings(path)
    assert s.audio.battery_mode == "pause"
    assert s.audio.battery_cpu_threads == 1
    assert s.audio.cpu_affinity == "efficiency"
    assert s.audio.max_spool_mb == 250
    assert s.audio.worker_stall_s == 180
    assert s.audio.echo_prefilter is False
    assert s.retention.ocr_text_days == 90
    assert s.timeline.fold_micro_switches is False
