"""Real SMTP email delivery and IMAP inbox receipt verification."""

from __future__ import annotations

import email as email_stdlib
import imaplib
import smtplib
from email.message import EmailMessage
from email.utils import make_msgid
from html import escape
from typing import Any, Dict, List, Optional

from config import get_settings
from database.db import DatabaseManager, get_db


def _format_quiz_text(quiz: List[Dict[str, Any]]) -> str:
    if not quiz:
        return "No quiz questions generated."
    lines: List[str] = []
    for idx, q in enumerate(quiz, start=1):
        lines.append(f"Q{idx} [{q.get('type', 'question').upper()}]: {q.get('question', '')}")
        options = q.get("options") or []
        for opt in options:
            lines.append(f"   - {opt}")
        lines.append(f"   Answer: {q.get('correct_answer', '')}")
        if q.get("explanation"):
            lines.append(f"   Explanation: {q['explanation']}")
        if q.get("citation"):
            lines.append(f"   Citation: {q['citation']}")
        lines.append("")
    return "\n".join(lines)


def _format_quiz_html(quiz: List[Dict[str, Any]]) -> str:
    if not quiz:
        return "<p>No quiz questions generated.</p>"
    blocks: List[str] = []
    for idx, q in enumerate(quiz, start=1):
        opts_html = ""
        if q.get("options"):
            items = "".join(f"<li>{escape(str(o))}</li>" for o in q["options"])
            opts_html = f"<ul>{items}</ul>"
        blocks.append(
            f"<div style='margin-bottom:16px;padding:12px;border:1px solid #e2e8f0;border-radius:8px;'>"
            f"<p><strong>Q{idx} [{escape(str(q.get('type', 'question')).upper())}]:</strong> "
            f"{escape(str(q.get('question', '')))}</p>"
            f"{opts_html}"
            f"<p><strong>Answer:</strong> {escape(str(q.get('correct_answer', '')))}</p>"
            f"<p><strong>Explanation:</strong> {escape(str(q.get('explanation', '')))}</p>"
            f"<p style='color:#475569;font-size:12px;'><em>{escape(str(q.get('citation', '')))}</em></p>"
            f"</div>"
        )
    return "\n".join(blocks)


class EmailService:
    """Sends approved study materials via SMTP and verifies receipt via IMAP."""

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self.settings = get_settings()
        self.db = db or get_db()

    def build_message(
        self,
        *,
        generation: Dict[str, Any],
        recipient: str,
        sender: Optional[str] = None,
    ) -> EmailMessage:
        from_addr = sender or self.settings.email_from or self.settings.smtp_username
        subject = f"[Approved Study Pack] {generation.get('subject', 'Course')} - {generation.get('topics', '')}"
        notes_md = generation.get("notes_markdown", "")
        quiz = generation.get("quiz") or []

        plain_body = (
            f"APPROVED STUDY MATERIAL & QUIZ\n"
            f"Subject: {generation.get('subject')}\n"
            f"Topics: {generation.get('topics')}\n"
            f"Approved By: {generation.get('approved_by', 'Teacher')}\n"
            f"Approved At: {generation.get('approved_at', '')}\n"
            f"Teacher Comments: {generation.get('teacher_comments', '')}\n\n"
            f"=== STUDY NOTES ===\n{notes_md}\n\n"
            f"=== QUIZ QUESTIONS ===\n{_format_quiz_text(quiz)}\n"
        )

        notes_html = escape(notes_md).replace("\n", "<br>")
        html_body = (
            "<html><body style='font-family:Segoe UI,Arial,sans-serif;color:#1e293b;'>"
            f"<h2>Approved Study Material &amp; Quiz</h2>"
            f"<p><strong>Subject:</strong> {escape(str(generation.get('subject', '')))}<br>"
            f"<strong>Topics:</strong> {escape(str(generation.get('topics', '')))}<br>"
            f"<strong>Approved By:</strong> {escape(str(generation.get('approved_by', 'Teacher')))}<br>"
            f"<strong>Approved At:</strong> {escape(str(generation.get('approved_at', '')))}</p>"
            f"<h3>Study Notes</h3><div style='background:#f8fafc;padding:12px;border-radius:8px;'>{notes_html}</div>"
            f"<h3>Quiz Questions</h3>{_format_quiz_html(quiz)}"
            "</body></html>"
        )

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = from_addr
        msg["To"] = recipient
        domain = from_addr.split("@")[-1] if "@" in from_addr else "localhost"
        msg["Message-ID"] = make_msgid(domain=domain)
        msg.set_content(plain_body)
        msg.add_alternative(html_body, subtype="html")
        return msg

    def send_approved_generation(
        self,
        *,
        generation_id: str,
        recipient: Optional[str] = None,
        n8n_execution_id: str = "",
    ) -> Dict[str, Any]:
        """Send an email ONLY if the generation has explicit human approval."""
        gen = self.db.get_generation(generation_id)
        if not gen:
            raise ValueError(f"Generation '{generation_id}' not found.")

        if gen.get("approval_status") != "approved":
            raise PermissionError(
                f"Email blocked: generation '{generation_id}' has approval_status='{gen.get('approval_status')}'. "
                "Explicit teacher approval is required before sending."
            )

        target_recipient = (recipient or self.settings.email_default_recipient).strip()
        if not target_recipient:
            raise ValueError("No recipient email address provided and EMAIL_DEFAULT_RECIPIENT is empty.")

        if not self.settings.email_enabled:
            return self.db.add_email_log(
                generation_id=generation_id,
                recipient=target_recipient,
                subject=f"[Approved Study Pack] {gen.get('subject', '')}",
                status="failed",
                error_message="EMAIL_ENABLED is set to false.",
                provider="smtp",
                n8n_execution_id=n8n_execution_id,
            )

        if not self.settings.has_smtp_credentials():
            err = "SMTP credentials are not configured in .env (SMTP_USERNAME / SMTP_PASSWORD)."
            log = self.db.add_email_log(
                generation_id=generation_id,
                recipient=target_recipient,
                subject=f"[Approved Study Pack] {gen.get('subject', '')}",
                status="failed",
                error_message=err,
                provider="smtp",
                n8n_execution_id=n8n_execution_id,
            )
            return log

        msg = self.build_message(generation=gen, recipient=target_recipient)
        message_id = str(msg["Message-ID"])

        try:
            if self.settings.smtp_port == 465 and not self.settings.smtp_use_tls:
                with smtplib.SMTP_SSL(self.settings.smtp_host, self.settings.smtp_port, timeout=20) as server:
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                    refused = server.send_message(msg)
            else:
                with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=20) as server:
                    server.ehlo()
                    if self.settings.smtp_use_tls:
                        server.starttls()
                        server.ehlo()
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                    refused = server.send_message(msg)

            if refused:
                return self.db.add_email_log(
                    generation_id=generation_id,
                    recipient=target_recipient,
                    subject=str(msg["Subject"]),
                    status="failed",
                    message_id=message_id,
                    provider="smtp",
                    n8n_execution_id=n8n_execution_id,
                    error_message=f"SMTP refused recipients: {refused}",
                )

            return self.db.add_email_log(
                generation_id=generation_id,
                recipient=target_recipient,
                subject=str(msg["Subject"]),
                status="sent",
                message_id=message_id,
                provider="smtp",
                n8n_execution_id=n8n_execution_id,
                details={
                    "smtp_host": self.settings.smtp_host,
                    "smtp_port": self.settings.smtp_port,
                    "delivery_stage": "smtp_accepted",
                    "note": "SMTP accepted message. Run IMAP inbox verification to confirm destination inbox receipt.",
                },
            )
        except Exception as exc:
            return self.db.add_email_log(
                generation_id=generation_id,
                recipient=target_recipient,
                subject=str(msg["Subject"]),
                status="failed",
                message_id=message_id,
                provider="smtp",
                n8n_execution_id=n8n_execution_id,
                error_message=str(exc),
            )

    def verify_inbox_receipt(self, email_log_id: str) -> Dict[str, Any]:
        """Verify via IMAP that the email with matching Message-ID actually arrived in the test inbox."""
        log = self.db.get_email_log(email_log_id)
        if not log:
            raise ValueError(f"Email log '{email_log_id}' not found.")

        if not self.settings.has_imap_credentials():
            return {
                "verified": False,
                "status": log["status"],
                "reason": "IMAP credentials not configured in .env (IMAP_HOST, IMAP_USERNAME, IMAP_PASSWORD).",
            }

        target_msg_id = log.get("message_id", "").strip()
        target_subject = log.get("subject", "").strip()

        try:
            with imaplib.IMAP4_SSL(self.settings.imap_host, self.settings.imap_port) as imap:
                imap.login(self.settings.imap_username, self.settings.imap_password)
                imap.select("INBOX")

                matched_uids: List[bytes] = []
                if target_msg_id:
                    status_code, data = imap.search(None, "HEADER", "Message-ID", target_msg_id)
                    if status_code == "OK" and data and data[0]:
                        matched_uids = data[0].split()

                if not matched_uids and target_subject:
                    status_code, data = imap.search(None, "SUBJECT", f'"{target_subject}"')
                    if status_code == "OK" and data and data[0]:
                        matched_uids = data[0].split()

                if not matched_uids:
                    return {
                        "verified": False,
                        "status": log["status"],
                        "reason": (
                            f"Message-ID '{target_msg_id}' not yet found in INBOX of "
                            f"{self.settings.imap_username}."
                        ),
                    }

                latest_uid = matched_uids[-1]
                _, msg_data = imap.fetch(latest_uid, "(RFC822.HEADER)")
                raw_header = msg_data[0][1] if msg_data and isinstance(msg_data[0], tuple) else b""
                parsed = email_stdlib.message_from_bytes(raw_header)
                updated = self.db.mark_email_verified(
                    email_log_id,
                    details={
                        "imap_host": self.settings.imap_host,
                        "imap_inbox": self.settings.imap_username,
                        "verified_message_id": parsed.get("Message-ID", target_msg_id),
                        "verified_date": parsed.get("Date", ""),
                    },
                )
                return {
                    "verified": True,
                    "status": "inbox_verified",
                    "log": updated,
                }
        except Exception as exc:
            return {
                "verified": False,
                "status": log["status"],
                "reason": f"IMAP verification failed: {exc}",
            }
