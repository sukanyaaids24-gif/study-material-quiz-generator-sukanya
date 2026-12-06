"""Tests for Human-in-the-Loop approval enforcement, n8n webhook client, and SMTP/IMAP email service."""

from __future__ import annotations

import smtplib
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest

from automation.email_service import EmailService
from automation.n8n_client import N8NClient
from config import get_settings
from database.db import DatabaseManager
from rag.retriever import RAGRetriever
from rag.vector_store import ChromaVectorStore
from workflow.graph import WorkflowRunner


def test_human_approval_pin_protection_and_email_gating(tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "hitl.db")
    gen = db.create_generation(subject="AI", topics="Search")
    db.update_generation(
        gen["id"],
        status="pending_approval",
        notes_markdown="BFS uses a queue [Source: ai.pdf, Page: 1].",
        quiz=[{"id": "Q1", "type": "mcq", "question": "What structure does BFS use?", "correct_answer": "Queue"}],
        citations=["[Source: ai.pdf, Page: 1]"],
    )

    email_svc = EmailService(db=db)
    # Sending before human approval MUST be blocked
    with pytest.raises(PermissionError, match="Explicit teacher approval is required"):
        email_svc.send_approved_generation(generation_id=gen["id"], recipient="student@example.com")

    # Wrong PIN MUST be rejected
    with pytest.raises(PermissionError, match="Invalid teacher approval PIN"):
        db.record_human_decision(
            gen_id=gen["id"],
            decision="approved",
            teacher_comments="Looks good",
            approved_by="Dr. Smith",
            pin="wrong-pin",
        )

    # Valid PIN approves and saves final_output
    expected_pin = get_settings().teacher_approval_pin
    approved = db.record_human_decision(
        gen_id=gen["id"],
        decision="approved",
        teacher_comments="Verified citations.",
        approved_by="Dr. Smith",
        pin=expected_pin,
    )
    assert approved["approval_status"] == "approved"
    assert approved["approved_by"] == "Dr. Smith"
    assert approved["final_output"]["notes_markdown"].startswith("BFS")


def test_smtp_email_send_and_imap_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = DatabaseManager(db_path=tmp_path / "email.db")
    gen = db.create_generation(subject="ML", topics="Trees")
    db.update_generation(
        gen["id"],
        notes_markdown="Decision trees split features [Source: ml.pdf, Page: 3].",
        quiz=[],
    )
    pin = get_settings().teacher_approval_pin
    db.record_human_decision(
        gen_id=gen["id"],
        decision="approved",
        teacher_comments="Approved for class.",
        approved_by="Prof. Ada",
        pin=pin,
    )

    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-secret-password")
    monkeypatch.setenv("EMAIL_FROM", "sender@example.com")
    monkeypatch.setenv("IMAP_HOST", "imap.example.com")
    monkeypatch.setenv("IMAP_USERNAME", "inbox@example.com")
    monkeypatch.setenv("IMAP_PASSWORD", "inbox-secret")

    sent_messages = []

    class _FakeSMTP:
        def __init__(self, host, port, timeout=20) -> None:
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def ehlo(self):
            return (250, b"OK")

        def starttls(self):
            return (220, b"Ready")

        def login(self, user, pwd):
            return (235, b"Auth OK")

        def send_message(self, msg):
            sent_messages.append(msg)
            return {}

    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP)

    email_svc = EmailService(db=db)
    log = email_svc.send_approved_generation(generation_id=gen["id"], recipient="inbox@example.com")

    assert log["status"] == "sent"
    assert log["message_id"]
    assert len(sent_messages) == 1
    assert "Decision trees split features" in sent_messages[0].as_string()

    # Now test IMAP inbox verification promoting status from 'sent' -> 'inbox_verified'
    import imaplib

    class _FakeIMAP:
        def __init__(self, host, port) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def login(self, user, pwd):
            return ("OK", [b"Logged in"])

        def select(self, mailbox):
            return ("OK", [b"1"])

        def search(self, charset, *criteria):
            return ("OK", [b"42"])

        def fetch(self, uid, part):
            header = f"Message-ID: {log['message_id']}\r\nDate: Sat, 05 Dec 2026 12:00:00 +0000\r\n".encode()
            return ("OK", [(b"42 (RFC822.HEADER)", header)])

    monkeypatch.setattr(imaplib, "IMAP4_SSL", _FakeIMAP)
    verified = email_svc.verify_inbox_receipt(log["id"])
    assert verified["verified"] is True
    assert verified["status"] == "inbox_verified"
    assert verified["log"]["verified_at"] is not None


def test_n8n_webhook_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N8N_WEBHOOK_URL", "http://localhost:5678/webhook/study-material-generate")
    monkeypatch.setenv("N8N_APPROVAL_WEBHOOK_URL", "http://localhost:5678/webhook/study-material-approve")

    captured: Dict[str, Any] = {}

    class _FakeHttpxClient:
        def __init__(self, timeout=15) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            captured["url"] = url
            captured["json"] = json
            return httpx.Response(200, json={"executionId": "exec-999", "status": "ok"})

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)

    client = N8NClient()
    res = client.trigger_approval_webhook({"generation_id": "g-1", "approval_status": "approved"})
    assert res["triggered"] is True
    assert res["execution_id"] == "exec-999"
    assert captured["url"].endswith("/study-material-approve")


def test_post_approval_workflow_runner_executes_n8n_and_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = DatabaseManager(db_path=tmp_path / "post_approval.db")
    gen = db.create_generation(subject="Databases", topics="SQL Indexes")
    db.update_generation(
        gen["id"],
        status="pending_approval",
        notes_markdown="B-Trees speed up range queries [Source: db.pdf, Page: 4].",
        quiz=[],
        citations=["[Source: db.pdf, Page: 4]"],
    )

    class _StubN8N:
        def trigger_approval_webhook(self, payload):
            return {"triggered": True, "status": "executed", "execution_id": "exec-555"}

    class _StubEmail:
        def send_approved_generation(self, *, generation_id, recipient=None, n8n_execution_id=""):
            return db.add_email_log(
                generation_id=generation_id,
                recipient=recipient or "test@example.com",
                subject="[Approved Study Pack] Databases",
                status="sent",
                message_id="<msg-1@example.com>",
                n8n_execution_id=n8n_execution_id,
            )

    isolated_retriever = RAGRetriever(
        db=db,
        vector_store=ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test_post_approval"),
    )
    runner = WorkflowRunner(
        db=db,
        retriever=isolated_retriever,
        n8n_client=_StubN8N(),  # type: ignore[arg-type]
        email_service=_StubEmail(),  # type: ignore[arg-type]
    )
    pin = get_settings().teacher_approval_pin
    final = runner.submit_human_decision(
        generation_id=gen["id"],
        decision="approved",
        teacher_comments="Ready for students",
        approved_by="Prof. Lee",
        pin=pin,
        recipient_email="class-test@example.com",
    )

    assert final["approval_status"] == "approved"
    assert final["n8n_result"]["execution_id"] == "exec-555"
    logs = db.list_email_logs(gen["id"])
    assert len(logs) == 1
    assert logs[0]["recipient"] == "class-test@example.com"
    assert logs[0]["n8n_execution_id"] == "exec-555"
