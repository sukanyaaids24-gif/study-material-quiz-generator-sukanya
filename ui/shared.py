"""Shared UI helpers and status formatters for Streamlit pages."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from a2a_service.client import A2AClient
from config import get_settings
from database.db import DatabaseManager


def render_status_badge(status: str) -> str:
    s = (status or "unknown").lower()
    mapping = {
        "approved": "🟢 Approved",
        "pending": "🟡 Pending Approval",
        "pending_approval": "🟡 Pending Approval",
        "rejected": "🔴 Rejected",
        "revision_requested": "🟠 Revision Requested",
        "failed": "🔴 Failed",
        "sent": "🔵 Sent (SMTP Accepted)",
        "delivered": "🟣 Delivered (Relay/n8n)",
        "inbox_verified": "🟢 Inbox Verified (IMAP)",
        "completed": "🟢 Completed",
        "escalated_to_teacher": "🔴 Escalated to Teacher",
        "revising": "🟠 Revising",
        "open": "🟡 Open",
    }
    return mapping.get(s, f"⚪ {status}")


def render_sidebar_diagnostics(db: DatabaseManager) -> None:
    """Display live environment and service connectivity indicators in the sidebar."""
    settings = get_settings()
    a2a_ok = A2AClient().health_check()

    st.sidebar.markdown("### System Status")
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Documents", len(db.list_documents()))
    col2.metric("Generations", len(db.list_generations()))

    st.sidebar.markdown(
        f"- **A2A Specialist (`:{settings.a2a_port}`):** {'🟢 Online' if a2a_ok else '🔴 Offline'}\n"
        f"- **LLM ({settings.llm_provider}):** {'🟢 Key Set' if settings.has_llm_credentials() else '🟡 Key Missing'}\n"
        f"- **SMTP Email:** {'🟢 Configured' if settings.has_smtp_credentials() else '🟡 Not Set'}\n"
        f"- **n8n Webhook:** {'🟢 Configured' if bool(settings.n8n_webhook_url) else '🟡 Not Set'}"
    )
    if not a2a_ok:
        st.sidebar.warning(
            "Start the standalone A2A Specialist service:\n"
            "`uvicorn a2a_service.main:app --port 8001`"
        )


def select_generation_dropdown(db: DatabaseManager, key_prefix: str) -> Dict[str, Any] | None:
    generations = db.list_generations(limit=50)
    if not generations:
        st.info("No generations yet. Upload study materials and run generation first.")
        return None

    active_id = st.session_state.get("active_generation_id")
    ids = [g["id"] for g in generations]
    default_idx = ids.index(active_id) if active_id in ids else 0

    labels = {
        g["id"]: f"[{g['id'][:8]}] {g['subject']} — {g['topics'][:36]} ({render_status_badge(g['approval_status'])})"
        for g in generations
    }
    chosen_id = st.selectbox(
        "Select Generation Run",
        options=ids,
        index=default_idx,
        format_func=lambda gid: labels.get(gid, gid),
        key=f"{key_prefix}_gen_select",
    )
    st.session_state["active_generation_id"] = chosen_id
    return db.get_generation(chosen_id)


def render_quiz_cards(quiz: List[Dict[str, Any]], show_answers: bool = True) -> None:
    if not quiz:
        st.info("No quiz questions in this generation.")
        return

    for idx, q in enumerate(quiz, start=1):
        qid = q.get("id") or f"Q{idx}"
        qtype = str(q.get("type", "mcq")).upper()
        diff = str(q.get("difficulty", "medium")).capitalize()
        with st.container(border=True):
            st.markdown(f"**{qid} · `{qtype}` · {diff}**")
            st.markdown(q.get("question", ""))
            options = q.get("options") or []
            if options:
                for opt in options:
                    st.markdown(f"- {opt}")
            if show_answers:
                with st.expander("Answer, Explanation & Source Citation", expanded=False):
                    st.success(f"**Correct Answer:** {q.get('correct_answer', '')}")
                    if q.get("explanation"):
                        st.write(f"**Explanation:** {q['explanation']}")
                    if q.get("citation"):
                        st.caption(f"Evidence: `{q['citation']}`")
