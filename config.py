"""Centralized configuration and environment loading."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
if sys.platform == "win32":
    _local_app = os.environ.get("LOCALAPPDATA", "")
    _crewai_needs_fallback = True
    if _local_app:
        try:
            (Path(_local_app) / "crewai" / "credentials").mkdir(parents=True, exist_ok=True)
            _crewai_needs_fallback = False
        except OSError:
            _crewai_needs_fallback = True
    if _crewai_needs_fallback:
        _fallback = BASE_DIR / "data" / "crewai_appdata"
        _fallback.mkdir(parents=True, exist_ok=True)
        os.environ["LOCALAPPDATA"] = str(_fallback)

ALLOWED_EXTENSIONS: FrozenSet[str] = frozenset({".pdf", ".docx", ".txt"})


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _resolve_path(raw: str, default_rel: str) -> Path:
    val = (raw or default_rel).strip()
    p = Path(val)
    if not p.is_absolute():
        p = BASE_DIR / p
    return p


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower())
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini/gemini-3.5-flash-lite").strip())
    llm_temperature: float = field(default_factory=lambda: _float_env("LLM_TEMPERATURE", 0.2))
    gemini_api_key: str = field(
        default_factory=lambda: (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())

    # RAG & Storage
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    )
    chroma_persist_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("CHROMA_PERSIST_DIR", ""), "data/chroma_db")
    )
    chroma_collection: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "study_materials").strip())
    chunk_size: int = field(default_factory=lambda: _int_env("CHUNK_SIZE", 800))
    chunk_overlap: int = field(default_factory=lambda: _int_env("CHUNK_OVERLAP", 150))
    top_k_retrieval: int = field(default_factory=lambda: _int_env("TOP_K_RETRIEVAL", 8))
    max_upload_size_mb: int = field(default_factory=lambda: _int_env("MAX_UPLOAD_SIZE_MB", 25))

    database_path: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("DATABASE_PATH", ""), "data/study_gen.db")
    )
    upload_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("UPLOAD_DIR", ""), "data/uploads")
    )

    # A2A Specialist Service
    a2a_host: str = field(default_factory=lambda: os.getenv("A2A_HOST", "127.0.0.1").strip())
    a2a_port: int = field(default_factory=lambda: _int_env("A2A_PORT", 8001))
    a2a_service_url: str = field(default_factory=lambda: os.getenv("A2A_SERVICE_URL", "http://127.0.0.1:8001").strip().rstrip("/"))
    a2a_timeout_seconds: int = field(default_factory=lambda: _int_env("A2A_TIMEOUT_SECONDS", 60))
    a2a_auth_token: str = field(
        default_factory=lambda: os.getenv("A2A_AUTH_TOKEN", "dev-a2a-shared-secret-change-me").strip()
    )

    # Workflow
    max_revision_count: int = field(default_factory=lambda: _int_env("MAX_REVISION_COUNT", 2))

    # Human Approval
    teacher_approval_pin: str = field(default_factory=lambda: os.getenv("TEACHER_APPROVAL_PIN", "teacher123").strip())

    # n8n Automation
    n8n_webhook_url: str = field(default_factory=lambda: os.getenv("N8N_WEBHOOK_URL", "").strip())
    n8n_approval_webhook_url: str = field(default_factory=lambda: os.getenv("N8N_APPROVAL_WEBHOOK_URL", "").strip())
    n8n_api_key: str = field(default_factory=lambda: os.getenv("N8N_API_KEY", "").strip())
    n8n_timeout_seconds: int = field(default_factory=lambda: _int_env("N8N_TIMEOUT_SECONDS", 15))

    # Email (SMTP / IMAP verification)
    email_enabled: bool = field(default_factory=lambda: _bool_env("EMAIL_ENABLED", True))
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", "smtp.gmail.com").strip())
    smtp_port: int = field(default_factory=lambda: _int_env("SMTP_PORT", 587))
    smtp_use_tls: bool = field(default_factory=lambda: _bool_env("SMTP_USE_TLS", True))
    smtp_username: str = field(default_factory=lambda: os.getenv("SMTP_USERNAME", "").strip())
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD", "").strip())
    email_from: str = field(default_factory=lambda: os.getenv("EMAIL_FROM", "").strip())
    email_default_recipient: str = field(default_factory=lambda: os.getenv("EMAIL_DEFAULT_RECIPIENT", "").strip())

    imap_host: str = field(default_factory=lambda: os.getenv("IMAP_HOST", "imap.gmail.com").strip())
    imap_port: int = field(default_factory=lambda: _int_env("IMAP_PORT", 993))
    imap_username: str = field(default_factory=lambda: os.getenv("IMAP_USERNAME", "").strip())
    imap_password: str = field(default_factory=lambda: os.getenv("IMAP_PASSWORD", "").strip())

    def ensure_directories(self) -> None:
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def has_llm_credentials(self) -> bool:
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key and not self.gemini_api_key.startswith("your_"))
        if self.llm_provider == "openai":
            return bool(self.openai_api_key and not self.openai_api_key.startswith("your_"))
        if self.llm_provider == "ollama":
            return True
        return bool(self.gemini_api_key or self.openai_api_key)

    def has_smtp_credentials(self) -> bool:
        return bool(
            self.smtp_host
            and self.smtp_username
            and self.smtp_password
            and not self.smtp_username.startswith("your_")
            and not self.smtp_password.startswith("your_")
        )

    def has_imap_credentials(self) -> bool:
        return bool(
            self.imap_host
            and self.imap_username
            and self.imap_password
            and not self.imap_username.startswith("your_")
            and not self.imap_password.startswith("your_")
        )


def get_settings() -> Settings:
    """Create a fresh Settings instance reflecting current environment variables."""
    load_dotenv(BASE_DIR / ".env", override=False)
    s = Settings()
    s.ensure_directories()
    return s
