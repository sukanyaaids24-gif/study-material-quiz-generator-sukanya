"""Pytest configuration for the Study Material & Quiz Generator test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
if sys.platform == "win32":
    fallback = ROOT_DIR / "data" / "crewai_appdata"
    fallback.mkdir(parents=True, exist_ok=True)
    local_app = os.environ.get("LOCALAPPDATA", "")
    try:
        (Path(local_app) / "crewai" / "credentials").mkdir(parents=True, exist_ok=True)
    except OSError:
        os.environ["LOCALAPPDATA"] = str(fallback)
