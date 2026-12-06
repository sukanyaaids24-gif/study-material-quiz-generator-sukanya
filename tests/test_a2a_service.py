"""Tests for the standalone FastAPI A2A Specialist service and JSON-RPC 2.0 client."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from a2a_service.client import A2AClient, A2AClientError
from a2a_service.main import app
from config import get_settings


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_a2a_agent_card_and_auth() -> None:
    client = TestClient(app)
    card_resp = client.get("/.well-known/agent-card.json")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["name"] == "Evidence & Technical Verification Specialist"
    assert card["supportedInterfaces"][0]["protocolBinding"] == "JSONRPC"

    # Reject unauthorized JSON-RPC call
    unauth = client.post(
        "/a2a/v1",
        json={"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {}},
    )
    assert unauth.status_code == 401


def test_a2a_message_send_detects_invented_citations_and_contradictions() -> None:
    client = TestClient(app)
    token = get_settings().a2a_auth_token
    payload = {
        "jsonrpc": "2.0",
        "id": "req-101",
        "method": "message/send",
        "params": {
            "message": {
                "role": "user",
                "messageId": "m-1",
                "parts": [
                    {
                        "kind": "data",
                        "data": {
                            "subject": "Machine Learning",
                            "topics": "Gradient Descent",
                            "notes_markdown": (
                                "## Gradient Descent\n"
                                "Gradient descent minimizes loss [Source: ml.pdf, Page: 2].\n"
                                "Fake claim [Source: invented.pdf, Page: 99]."
                            ),
                            "quiz": [
                                {
                                    "id": "Q1",
                                    "type": "mcq",
                                    "question": "What does gradient descent minimize?",
                                    "correct_answer": "loss function",
                                    "explanation": "It minimizes the loss function.",
                                    "citation": "[Source: ml.pdf, Page: 2]",
                                },
                                {
                                    "id": "Q2",
                                    "type": "true_false",
                                    "question": "Aliens invented backpropagation in 1920.",
                                    "correct_answer": "True",
                                    "explanation": "Unsupported fact.",
                                    "citation": "[Source: missing.pdf, Page: 42]",
                                },
                            ],
                            "passages": [
                                {
                                    "filename": "ml.pdf",
                                    "page_number": 2,
                                    "citation": "[Source: ml.pdf, Page: 2]",
                                    "text": "Gradient descent always minimizes the loss function iteratively.",
                                },
                                {
                                    "filename": "ml_alt.pdf",
                                    "page_number": 4,
                                    "citation": "[Source: ml_alt.pdf, Page: 4]",
                                    "text": "Gradient descent never minimizes the loss function in non-convex cases.",
                                },
                            ],
                            "reviewer_feedback": {"approved": True},
                        },
                    }
                ],
            }
        },
    }

    resp = client.post("/a2a/v1", json=payload, headers={"X-A2A-Token": token})
    assert resp.status_code == 200
    body = resp.json()
    task = body["result"]["task"]
    assert task["status"]["state"] == "completed"
    report = task["artifacts"][0]["parts"][0]["data"]

    assert report["verification_status"] == "needs_revision"
    assert report["agrees_with_reviewer"] is False
    issue_types = {i["issue_type"] for i in report["flagged_issues"]}
    assert "invented_citation" in issue_types
    assert len(report["passage_contradictions"]) >= 1

    # Verify tasks/get works for the persisted task ID
    get_resp = client.post(
        "/a2a/v1",
        json={"jsonrpc": "2.0", "id": "req-102", "method": "tasks/get", "params": {"id": task["id"]}},
        headers={"X-A2A-Token": token},
    )
    assert get_resp.status_code == 200
    assert get_resp.json()["result"]["task"]["id"] == task["id"]


def test_real_subprocess_a2a_http_communication() -> None:
    """Spawn the actual FastAPI A2A server in a separate OS process and verify live HTTP A2A RPC."""
    port = _free_port()
    root_dir = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["A2A_PORT"] = str(port)
    env["A2A_SERVICE_URL"] = f"http://127.0.0.1:{port}"
    env["PYTHONPATH"] = str(root_dir)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "a2a_service.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(root_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        a2a_client = A2AClient(base_url=f"http://127.0.0.1:{port}", timeout_seconds=10)
        ready = False
        for _ in range(30):
            if a2a_client.health_check():
                ready = True
                break
            time.sleep(0.25)
        if not ready:
            pytest.fail("Standalone A2A FastAPI process failed to become healthy in time.")

        res = a2a_client.verify_content(
            subject="Data Structures",
            topics="Stacks and Queues",
            notes_markdown="Stacks follow LIFO order [Source: ds.txt, Page: 2].",
            quiz=[
                {
                    "id": "Q1",
                    "type": "mcq",
                    "question": "Which discipline does a stack follow?",
                    "options": ["FIFO", "LIFO", "Random", "Priority"],
                    "correct_answer": "LIFO",
                    "explanation": "Stacks follow Last-In, First-Out (LIFO) discipline.",
                    "citation": "[Source: ds.txt, Page: 2]",
                }
            ],
            passages=[
                {
                    "filename": "ds.txt",
                    "page_number": 2,
                    "citation": "[Source: ds.txt, Page: 2]",
                    "text": "A stack follows the Last-In, First-Out (LIFO) discipline with O(1) push and pop.",
                }
            ],
            reviewer_feedback={"approved": True},
        )
        assert res["task_state"] == "completed"
        assert res["report"]["verification_status"] == "approved"
        assert "[Source: ds.txt, Page: 2]" in res["report"]["evidence_references"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
