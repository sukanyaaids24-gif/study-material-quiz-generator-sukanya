"""HTTP client for triggering genuine n8n webhook workflows."""

from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

from config import get_settings


class N8NClient:
    """Dispatches generation and approval events to real n8n webhook endpoints."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.n8n_api_key:
            headers["X-N8N-API-KEY"] = self.settings.n8n_api_key
        return headers

    def trigger_generation_webhook(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Trigger the n8n generation webhook; never fakes execution if unavailable."""
        url = self.settings.n8n_webhook_url
        if not url:
            return {
                "triggered": False,
                "status": "not_configured",
                "message": "N8N_WEBHOOK_URL is not configured in .env.",
            }
        return self._post(url, payload)

    def trigger_approval_webhook(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Notify n8n of teacher approval so n8n can execute downstream email delivery."""
        url = self.settings.n8n_approval_webhook_url or self.settings.n8n_webhook_url
        if not url:
            return {
                "triggered": False,
                "status": "not_configured",
                "message": "N8N_APPROVAL_WEBHOOK_URL is not configured in .env.",
            }
        return self._post(url, payload)

    def _post(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            with httpx.Client(timeout=self.settings.n8n_timeout_seconds) as client:
                resp = client.post(url, json=payload, headers=self._headers())
                body: Any
                try:
                    body = resp.json()
                except Exception:
                    body = {"raw_text": resp.text}

                if resp.is_success:
                    execution_id = ""
                    if isinstance(body, dict):
                        execution_id = str(body.get("executionId") or body.get("execution_id") or "")
                    return {
                        "triggered": True,
                        "status": "executed",
                        "http_status": resp.status_code,
                        "execution_id": execution_id,
                        "response": body,
                        "url": url,
                    }

                return {
                    "triggered": False,
                    "status": "http_error",
                    "http_status": resp.status_code,
                    "message": f"n8n returned HTTP {resp.status_code}",
                    "response": body,
                    "url": url,
                }
        except Exception as exc:
            return {
                "triggered": False,
                "status": "unreachable",
                "message": f"Could not reach n8n webhook at {url}: {exc}",
                "url": url,
            }
