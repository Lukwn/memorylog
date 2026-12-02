"""Exclusion rules.

Two levels:
- full: nothing is stored but an 'excluded' gap (no app, title, image or text);
- screen: the time is tracked under the app name, but the window title, the
  screenshots and their OCR are not stored (e.g. chat apps). Audio is unaffected.
"""

from __future__ import annotations

import re

from memorylog.config import ExclusionConfig


class ExclusionMatcher:
    def __init__(self, cfg: ExclusionConfig) -> None:
        self._processes = {p.lower() for p in cfg.processes}
        self._patterns = [re.compile(p) for p in cfg.title_patterns]
        self._screen_processes = {p.lower() for p in cfg.screen_processes}
        self._screen_patterns = [re.compile(p) for p in cfg.screen_title_patterns]

    def is_excluded(self, process_name: str | None, title: str | None) -> bool:
        return self._match(process_name, title, self._processes, self._patterns)

    def is_screen_excluded(self, process_name: str | None, title: str | None) -> bool:
        return self._match(process_name, title, self._screen_processes, self._screen_patterns)

    @staticmethod
    def _match(process_name, title, processes, patterns) -> bool:
        if process_name and process_name.lower() in processes:
            return True
        if title:
            return any(p.search(title) for p in patterns)
        return False
