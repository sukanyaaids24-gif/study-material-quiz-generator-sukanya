"""LLM configuration factory for CrewAI agents."""

from __future__ import annotations

import os
from typing import Optional

from crewai import LLM

from config import Settings, get_settings


def build_crewai_llm(settings: Optional[Settings] = None) -> LLM:
    """Create a configured CrewAI LLM instance from environment settings."""
    cfg = settings or get_settings()
    if not cfg.has_llm_credentials():
        raise RuntimeError(
            "LLM credentials are not configured. Set GEMINI_API_KEY (or OPENAI_API_KEY) "
            "in your .env file before running CrewAI generation."
        )

    model = cfg.llm_model
    api_key: Optional[str] = None

    if cfg.llm_provider == "gemini" or model.startswith("gemini/"):
        api_key = cfg.gemini_api_key
        if not model.startswith("gemini/"):
            model = f"gemini/{model}"
        # Ensure LiteLLM / Google SDK sees the key in process env
        os.environ.setdefault("GEMINI_API_KEY", api_key)
        os.environ.setdefault("GOOGLE_API_KEY", api_key)
    elif cfg.llm_provider == "openai":
        api_key = cfg.openai_api_key
        os.environ.setdefault("OPENAI_API_KEY", api_key)
    elif cfg.llm_provider == "ollama":
        if not model.startswith("ollama/"):
            model = f"ollama/{model}"

    kwargs = {
        "model": model,
        "temperature": cfg.llm_temperature,
    }
    if api_key:
        kwargs["api_key"] = api_key
    return LLM(**kwargs)
