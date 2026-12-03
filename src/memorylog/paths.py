"""Filesystem locations used by memorylog."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "memorylog"


def config_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(base) / APP_NAME


def default_config_path() -> Path:
    override = os.environ.get("MEMORYLOG_CONFIG")
    return Path(override) if override else config_dir() / "config.toml"


def default_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / APP_NAME


class DataPaths:
    """Derived paths inside the data directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def db(self) -> Path:
        return self.root / "memorylog.db"

    @property
    def screenshots(self) -> Path:
        return self.root / "screenshots"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def daily(self) -> Path:
        return self.root / "daily"

    @property
    def audio_spool(self) -> Path:
        return self.root / "audio_spool"

    @property
    def audio_archive(self) -> Path:
        return self.root / "audio"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def speaker_models(self) -> Path:
        return self.models / "speakers"

    @property
    def semantic_models(self) -> Path:
        return self.models / "semantic"

    @property
    def voice_clips(self) -> Path:
        return self.root / "voice_clips"

    def ensure(self) -> None:
        for p in (self.root, self.screenshots, self.logs, self.audio_spool):
            p.mkdir(parents=True, exist_ok=True)
