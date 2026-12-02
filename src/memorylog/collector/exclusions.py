"""Exclusion rules.

Two levels:
- full: nothing is stored but an 'excluded' gap (no app, title, image or text);
- screen: the time is tracked under the app name, but the window title, the
  screenshots and their OCR are not stored (e.g. chat apps). Audio is unaffected.
"""

from __future__ import annotations

import re

from memorylog.config import ExclusionConfig


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


class ExclusionMatcher:
    def __init__(self, cfg: ExclusionConfig) -> None:
        self._processes = {p.lower() for p in cfg.processes}
        self._norm_processes = {
            tok for p in self._processes if (tok := _norm_token(p.removesuffix(".exe")))
        }
        self._patterns = [re.compile(p) for p in cfg.title_patterns]
        self._screen_processes = {p.lower() for p in cfg.screen_processes}
        self._screen_patterns = [re.compile(p) for p in cfg.screen_title_patterns]

    def is_excluded(self, process_name: str | None, title: str | None) -> bool:
        return self._match(process_name, title, self._processes, self._patterns)

    def is_excluded_app(self, app: str | None) -> bool:
        """Check an executable name or a UWP/MSIX package family name (e.g.
        'msteams_8wekyb3d8bbwe') against `[exclusions] processes`."""
        if not app:
            return False
        if self.is_excluded(app, None):
            return True
        low = app.lower()
        if low.endswith(".exe") or not self._norm_processes:
            return False
        pkg = low.split("_", 1)[0]
        tokens = [
            tok
            for part in pkg.split(".")
            if part not in ("microsoft", "windows")
            and len(tok := _norm_token(part)) >= 4
            and not tok.isdigit()
        ] or [_norm_token(pkg)]
        return any(
            tok
            and any(
                tok == excl or (len(excl) >= 4 and (tok in excl or excl in tok))
                for excl in self._norm_processes
            )
            for tok in tokens
        )

    def is_screen_excluded(self, process_name: str | None, title: str | None) -> bool:
        return self._match(process_name, title, self._screen_processes, self._screen_patterns)

    @staticmethod
    def _match(process_name, title, processes, patterns) -> bool:
        if process_name and process_name.lower() in processes:
            return True
        if title:
            return any(p.search(title) for p in patterns)
        return False
