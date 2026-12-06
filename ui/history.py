"""Page 7: Generation, Approval & Email Delivery History."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import DatabaseManager
from ui.shared import render_status_badge


def render_history_page(db: DatabaseManager) -> None:
    st.title("Generation & Delivery History")
    st.write("Audit trail of generated study materials, teacher approvals, n8n executions, and email delivery states.")

    gens = db.list_generations(limit=100)
    emails = db.list_email_logs()
    email_by_gen = {}
    for e in emails:
        email_by_gen.setdefault(e["generation_id"], []).append(e)

    status_filter = st.selectbox(
        "Filter by Approval Status",
        options=["all", "pending", "approved", "revision_requested", "rejected"],
        index=0,
    )

    filtered = [
        g for g in gens if status_filter == "all" or g["approval_status"] == status_filter
    ]

    if not filtered:
        st.info("No generations match the selected filter.")
    else:
        rows = []
        for g in filtered:
            g_emails = email_by_gen.get(g["id"], [])
            latest_email_status = g_emails[0]["status"] if g_emails else "not_sent"
            rows.append(
                {
                    "ID": g["id"][:8],
                    "Subject": g["subject"],
                    "Topics": g["topics"],
                    "Questions": len(g.get("quiz") or []),
                    "Conflicts": len(g.get("conflicts") or []),
                    "Approval": render_status_badge(g["approval_status"]),
                    "Approved By": g.get("approved_by") or "-",
                    "Email Status": render_status_badge(latest_email_status) if g_emails else "Not Sent",
                    "Updated": g["updated_at"][:19].replace("T", " "),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Email Delivery Audit Log")
    if not emails:
        st.info("No email deliveries recorded.")
    else:
        email_rows = [
            {
                "Log ID": e["id"][:8],
                "Generation": e["generation_id"][:8],
                "Recipient": e["recipient"],
                "Status": render_status_badge(e["status"]),
                "Message-ID": e.get("message_id") or "-",
                "Provider": e.get("provider", "smtp"),
                "n8n Exec ID": e.get("n8n_execution_id") or "-",
                "Sent At": e["sent_at"][:19].replace("T", " "),
                "Verified At": (e["verified_at"][:19].replace("T", " ")) if e.get("verified_at") else "-",
            }
            for e in emails
        ]
        st.dataframe(pd.DataFrame(email_rows), use_container_width=True, hide_index=True)
