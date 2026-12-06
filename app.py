"""Main Streamlit application entrypoint for the Study Material & Quiz Generator."""

from __future__ import annotations

import streamlit as st

from database.db import get_db
from ui.agents import render_agents_page
from ui.approval import render_approval_page
from ui.dashboard import render_dashboard_page
from ui.history import render_history_page
from ui.notes import render_notes_page
from ui.quiz import render_quiz_page
from ui.shared import render_sidebar_diagnostics
from ui.upload import render_upload_page

st.set_page_config(
    page_title="Study Material & Quiz Generator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    db = get_db()

    st.sidebar.title("🎓 StudyGen Multi-Agent")
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "1. Dashboard",
            "2. Upload Study Materials",
            "3. Generate Study Notes",
            "4. Generate Quiz",
            "5. Agent Activity",
            "6. Review and Approval",
            "7. History",
        ],
    )
    st.sidebar.divider()
    render_sidebar_diagnostics(db)

    if page.startswith("1."):
        render_dashboard_page(db)
    elif page.startswith("2."):
        render_upload_page(db)
    elif page.startswith("3."):
        render_notes_page(db)
    elif page.startswith("4."):
        render_quiz_page(db)
    elif page.startswith("5."):
        render_agents_page(db)
    elif page.startswith("6."):
        render_approval_page(db)
    elif page.startswith("7."):
        render_history_page(db)


if __name__ == "__main__":
    main()
