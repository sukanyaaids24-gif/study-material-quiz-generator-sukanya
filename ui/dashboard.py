"""Page 1: Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from a2a_service.client import A2AClient
from config import get_settings
from database.db import DatabaseManager
from ui.shared import render_status_badge


def render_dashboard_page(db: DatabaseManager) -> None:
    st.title("Study Material & Quiz Generator Dashboard")
    st.caption(
        "Multi-Agent RAG Architecture · CrewAI + LangGraph + ChromaDB + Sentence Transformers + FastAPI A2A + n8n + SMTP"
    )

    docs = db.list_documents()
    gens = db.list_generations(limit=100)
    emails = db.list_email_logs()
    settings = get_settings()
    a2a_online = A2AClient().health_check()

    pending_count = sum(1 for g in gens if g["approval_status"] == "pending")
    approved_count = sum(1 for g in gens if g["approval_status"] == "approved")
    verified_emails = sum(1 for e in emails if e["status"] == "inbox_verified")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Uploaded Documents", len(docs))
    m2.metric("Total Generations", len(gens))
    m3.metric("Pending Approval", pending_count)
    m4.metric("Approved / Verified Emails", f"{approved_count} / {verified_emails}")

    st.subheader("Architecture & Service Readiness")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.info(
            "**1. RAG Engine**\n\n"
            f"Embeddings: `{settings.embedding_model.split('/')[-1]}`\n\n"
            f"Total Chunks: `{sum(d['chunk_count'] for d in docs)}`"
        )
    with c2:
        st.info(
            "**2. CrewAI Agents**\n\n"
            f"Provider: `{settings.llm_provider}`\n\n"
            f"Status: {'Ready' if settings.has_llm_credentials() else 'API Key Missing'}"
        )
    with c3:
        if a2a_online:
            st.success(f"**3. A2A Specialist**\n\nOnline at `{settings.a2a_service_url}`")
        else:
            st.error(f"**3. A2A Specialist**\n\nOffline (`{settings.a2a_service_url}`)")
    with c4:
        st.info(
            "**4. n8n & SMTP**\n\n"
            f"n8n: {'Configured' if settings.n8n_webhook_url else 'Not Set'}\n\n"
            f"SMTP: {'Configured' if settings.has_smtp_credentials() else 'Not Set'}"
        )

    st.subheader("Recent Generations")
    if not gens:
        st.info("No study packs generated yet. Start by uploading course materials on the **Upload Study Materials** page.")
        return

    rows = []
    for g in gens[:10]:
        rows.append(
            {
                "ID": g["id"][:8],
                "Subject": g["subject"],
                "Topics": g["topics"],
                "Questions": len(g.get("quiz") or []),
                "Conflicts": len(g.get("conflicts") or []),
                "Revisions": g.get("revision_count", 0),
                "Approval Status": render_status_badge(g["approval_status"]),
                "Created": g["created_at"][:19].replace("T", " "),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
