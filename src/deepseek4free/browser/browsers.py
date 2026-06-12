"""Locate a Chromium/Chrome browser binary across platforms.

The original code hardcoded ``/usr/bin/google-chrome``, which fails on macOS and
Windows. This resolves a usable binary per-OS, honouring an override env var.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import List, Optional

_CANDIDATES = {
    "darwin": [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    ],
    "linux": [
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/brave-browser",
    ],
    "win32": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
}

_PATH_NAMES = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"]


def find_browser_path() -> Optional[str]:
    """Return a browser executable path, or None if none is found.

    Override with the ``DEEPSEEK_BROWSER_PATH`` environment variable.
    """
    override = os.getenv("DEEPSEEK_BROWSER_PATH")
    if override and os.path.exists(override):
        return override

    candidates: List[str] = _CANDIDATES.get(sys.platform, _CANDIDATES["linux"])
    for path in candidates:
        if os.path.exists(path):
            return path

    for name in _PATH_NAMES:
        found = shutil.which(name)
        if found:
            return found

    return None
