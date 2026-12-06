"""Page 6: Teacher Human-in-the-Loop Review, Conflict Resolution, Approval & Email Delivery."""

from __future__ import annotations

import streamlit as st

from automation.email_service import EmailService
from config import get_settings
from database.db import DatabaseManager
from ui.shared import render_quiz_cards, render_status_badge, select_generation_dropdown
from workflow.graph import WorkflowRunner


def render_approval_page(db: DatabaseManager) -> None:
    st.title("Teacher Review & Approval Dashboard")
    st.write(
        "Human-in-the-Loop Gate: generated study materials and quizzes are never emailed until explicitly approved."
    )

    gen = select_generation_dropdown(db, "approval_page")
    if not gen:
        return

    settings = get_settings()
    st.markdown(f"**Current Status:** {render_status_badge(gen['approval_status'])} · **Revisions:** `{gen.get('revision_count', 0)}`")

    # 1. Conflict Detection Panel
    conflicts = gen.get("conflicts") or []
    st.subheader(f"Detected Conflicts & Escalations ({len(conflicts)})")
    if not conflicts:
        st.success("No unresolved conflicts detected between CrewAI Accuracy Reviewer, A2A Specialist, and source passages.")
    else:
        for c in conflicts:
            sev = str(c.get("severity", "medium")).upper()
            st.error(
                f"**[{sev}] {c.get('conflict_type', 'conflict')}** ({c.get('source', 'System')}) — "
                f"{c.get('description', '')}\n\n"
                f"Status: `{c.get('status', 'open')}` | Evidence: `{', '.join(c.get('evidence_references') or [])}`"
            )

    # 2. Reviewer & A2A Feedback Summary
    col_rev, col_a2a = st.columns(2)
    with col_rev:
        with st.expander("CrewAI Accuracy Reviewer Feedback", expanded=True):
            st.json(gen.get("reviewer_feedback") or {})
    with col_a2a:
        with st.expander("A2A Specialist Verification Report", expanded=True):
            st.json((gen.get("a2a_verification") or {}).get("report") or gen.get("a2a_verification") or {})

    # 3. Content Inspection
    tab_notes, tab_quiz, tab_cits = st.tabs(["Study Notes", "Quiz Questions", "Source Citations"])
    with tab_notes:
        st.markdown(gen.get("notes_markdown") or "_No notes generated._")
    with tab_quiz:
        render_quiz_cards(gen.get("quiz") or [], show_answers=True)
    with tab_cits:
        for cit in gen.get("citations") or []:
            st.code(cit, language=None)
        if not gen.get("citations"):
            st.info("No citations extracted.")

    st.divider()
    st.subheader("Teacher Decision & Authorization")
    with st.form("teacher_approval_form"):
        c1, c2, c3 = st.columns(3)
        approved_by = c1.text_input("Teacher Name", value=gen.get("approved_by") or "Prof. Reviewer")
        pin_input = c2.text_input("Authorization PIN", type="password", help="Configured via TEACHER_APPROVAL_PIN in .env")
        recipient_email = c3.text_input(
            "Recipient Inbox Email",
            value=settings.email_default_recipient,
            placeholder="test_inbox@example.com",
        )
        teacher_comments = st.text_area(
            "Teacher Comments / Revision Instructions",
            value=gen.get("teacher_comments") or "",
        )

        b1, b2, b3 = st.columns(3)
        approve_clicked = b1.form_submit_button("✅ Approve & Send", type="primary")
        revise_clicked = b2.form_submit_button("🔁 Request Revision")
        reject_clicked = b3.form_submit_button("❌ Reject Output")

    decision = None
    if approve_clicked:
        decision = "approved"
    elif revise_clicked:
        decision = "revision_requested"
    elif reject_clicked:
        decision = "rejected"

    if decision:
        try:
            with st.spinner(f"Processing teacher decision '{decision}'..."):
                runner = WorkflowRunner(db=db)
                updated = runner.submit_human_decision(
                    generation_id=gen["id"],
                    decision=decision,
                    teacher_comments=teacher_comments.strip(),
                    approved_by=approved_by.strip() or "Teacher",
                    pin=pin_input,
                    recipient_email=recipient_email.strip(),
                )
            st.success(f"Decision recorded: {render_status_badge(updated['approval_status'])}")
            st.rerun()
        except PermissionError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Failed to process decision: {exc}")

    # 4. Email Delivery & Real Inbox Verification Section
    st.divider()
    st.subheader("Email Delivery & Real Inbox Verification")
    email_logs = db.list_email_logs(generation_id=gen["id"])
    if not email_logs:
        st.info("No email deliveries logged for this generation yet.")
    else:
        email_svc = EmailService(db=db)
        for log in email_logs:
            with st.container(border=True):
                c_left, c_right = st.columns([3, 1])
                c_left.markdown(
                    f"**Status:** {render_status_badge(log['status'])} · **To:** `{log['recipient']}`\n\n"
                    f"**Subject:** {log['subject']}\n\n"
                    f"**Message-ID:** `{log.get('message_id') or 'N/A'}` · "
                    f"**Provider:** `{log.get('provider')}` · "
                    f"**Sent:** `{log['sent_at'][:19].replace('T', ' ')}`"
                )
                if log.get("error_message"):
                    c_left.error(f"Error: {log['error_message']}")
                if log.get("verified_at"):
                    c_left.success(f"Inbox receipt confirmed via IMAP at `{log['verified_at'][:19].replace('T', ' ')}`")
                if log["status"] in {"sent", "delivered"} and c_right.button(
                    "Verify Receipt in Inbox (IMAP)", key=f"verify_imap_{log['id']}"
                ):
                    res = email_svc.verify_inbox_receipt(log["id"])
                    if res.get("verified"):
                        st.success("Inbox receipt verified!")
                        st.rerun()
                    else:
                        st.warning(res.get("reason", "Could not verify receipt yet."))
