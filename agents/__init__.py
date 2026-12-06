"""CrewAI multi-agent system for study material analysis, quiz creation, and accuracy review."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _configure_crewai_env() -> None:
    """Ensure CrewAI telemetry is disabled and storage directory is writable."""
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        needs_fallback = True
        if local_app:
            test_dir = Path(local_app) / "crewai" / "credentials"
            try:
                test_dir.mkdir(parents=True, exist_ok=True)
                needs_fallback = False
            except OSError:
                needs_fallback = True
        if needs_fallback:
            fallback = Path(__file__).resolve().parent.parent / "data" / "crewai_appdata"
            fallback.mkdir(parents=True, exist_ok=True)
            os.environ["LOCALAPPDATA"] = str(fallback)


_configure_crewai_env()

from agents.crew import StudyMaterialCrew, extract_json_block
from agents.llm_factory import build_crewai_llm

__all__ = ["StudyMaterialCrew", "build_crewai_llm", "extract_json_block"]
