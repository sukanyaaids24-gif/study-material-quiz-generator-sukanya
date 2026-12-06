"""HTTP JSON-RPC 2.0 client for communicating with the external A2A Specialist service."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

import httpx

from config import get_settings


class A2AClientError(RuntimeError):
    """Raised when communication with the external A2A Specialist fails."""


class A2AClient:
    """Discovers the A2A Agent Card and sends verification tasks via JSON-RPC 2.0."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        auth_token: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.a2a_service_url).rstrip("/")
        self.auth_token = auth_token if auth_token is not None else settings.a2a_auth_token
        self.timeout = timeout_seconds if timeout_seconds is not None else settings.a2a_timeout_seconds

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["X-A2A-Token"] = self.auth_token
        return headers

    def discover_agent(self) -> Dict[str, Any]:
        """Fetch the remote agent's Agent Card from /.well-known/agent-card.json."""
        url = f"{self.base_url}/.well-known/agent-card.json"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(url)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            raise A2AClientError(f"Failed to discover A2A Agent Card at {url}: {exc}") from exc

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/health")
                return resp.status_code == 200
        except Exception:
            return False

    def verify_content(
        self,
        *,
        subject: str,
        topics: str,
        notes_markdown: str,
        quiz: List[Dict[str, Any]],
        passages: List[Dict[str, Any]],
        reviewer_feedback: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Discover the A2A specialist endpoint and dispatch a message/send JSON-RPC request."""
        agent_card = self.discover_agent()
        rpc_endpoint = f"{self.base_url}/a2a/v1"
        interfaces = agent_card.get("supportedInterfaces") or []
        if interfaces and isinstance(interfaces[0], dict) and interfaces[0].get("url"):
            candidate = str(interfaces[0]["url"])
            # Preserve configured host/port if the card advertises local binding
            if candidate.startswith("http"):
                rpc_endpoint = candidate

        request_id = f"rpc-{uuid.uuid4().hex[:8]}"
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "messageId": str(uuid.uuid4()),
                    "parts": [
                        {
                            "kind": "text",
                            "text": (
                                f"Verify study notes and quiz for subject '{subject}' "
                                f"and topics '{topics}' against {len(passages)} retrieved passages."
                            ),
                        },
                        {
                            "kind": "data",
                            "data": {
                                "subject": subject,
                                "topics": topics,
                                "notes_markdown": notes_markdown,
                                "quiz": quiz,
                                "passages": passages,
                                "reviewer_feedback": reviewer_feedback or {},
                            },
                        },
                    ],
                },
                "metadata": {"source": "langgraph-orchestrator"},
            },
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(rpc_endpoint, json=rpc_payload, headers=self._headers())
                resp.raise_for_status()
                body = resp.json()
        except Exception as exc:
            raise A2AClientError(f"A2A message/send request to {rpc_endpoint} failed: {exc}") from exc

        if body.get("error"):
            err = body["error"]
            raise A2AClientError(f"A2A JSON-RPC error {err.get('code')}: {err.get('message')}")

        task = (body.get("result") or {}).get("task") or {}
        artifacts = task.get("artifacts") or []
        report: Dict[str, Any] = {}
        if artifacts:
            for part in artifacts[0].get("parts") or []:
                if part.get("kind") == "data" and isinstance(part.get("data"), dict):
                    report = part["data"]
                    break

        return {
            "task_id": task.get("id"),
            "task_state": (task.get("status") or {}).get("state"),
            "agent_card": {
                "name": agent_card.get("name"),
                "version": agent_card.get("version"),
                "endpoint": rpc_endpoint,
            },
            "rpc_request_id": request_id,
            "report": report,
        }
