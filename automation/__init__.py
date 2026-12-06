"""Automation integrations for SMTP email delivery, IMAP verification, and n8n webhooks."""

from automation.email_service import EmailService
from automation.n8n_client import N8NClient

__all__ = ["EmailService", "N8NClient"]
