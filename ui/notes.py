"""Page 3: Generate Study Notes (and trigger Multi-Agent LangGraph Workflow)."""

from __future__ import annotations

import streamlit as st

from automation.n8n_client import N8NClient
from config import get_settings
from database.db import DatabaseManager
from ui.shared import select_generation_dropdown
from workflow.graph import WorkflowRunner


def render_notes_page(db: DatabaseManager) -> None:
    st.title("Generate Study Notes")
    st.write("Select indexed materials, define your subject and topics, and run the Multi-Agent RAG workflow.")

    docs = db.list_documents()
    settings = get_settings()

    if not settings.has_llm_credentials():
        st.warning(
            "No LLM API key detected in `.env` (`GEMINI_API_KEY` or `OPENAI_API_KEY`). "
            "Configure a valid API key before running CrewAI generation."
        )

    if not docs:
        st.info("Upload at least one PDF, DOCX, or TXT document first on the **Upload Study Materials** page.")
        return

    with st.form("generate_notes_form"):
        selected_docs = st.multiselect(
            "Select Source Documents",
            options=[d["id"] for d in docs],
            default=[d["id"] for d in docs],
            format_func=lambda did: next((f"{x['filename']} ({x['page_count']}p)" for x in docs if x["id"] == did), did),
        )
        col1, col2 = st.columns(2)
        subject = col1.text_input("Subject / Course Name", value="Machine Learning")
        detail_level = col2.selectbox("Note Detail Level", ["concise", "standard", "comprehensive"], index=1)
        topics = st.text_area(
            "Topics to Cover",
            placeholder="e.g., Supervised learning, gradient descent, overfitting and regularization",
        )

        with st.expander("Quiz & Automation Options (included in workflow run)", expanded=False):
            qcol1, qcol2, qcol3 = st.columns(3)
            difficulty = qcol1.selectbox("Quiz Difficulty", ["easy", "medium", "hard"], index=1)
            num_questions = qcol2.slider("Number of Questions", min_value=1, max_value=15, value=5)
            question_types = qcol3.multiselect(
                "Question Types",
                options=["mcq", "true_false", "short_answer"],
                default=["mcq", "true_false", "short_answer"],
            )
            trigger_n8n_start = st.checkbox("Notify n8n generation webhook on start", value=False)

        submitted = st.form_submit_button("Run Multi-Agent Generation", type="primary")

    if submitted:
        if not topics.strip():
            st.error("Please enter one or more topics.")
        elif not selected_docs:
            st.error("Please select at least one source document.")
        else:
            status_box = st.status("Running LangGraph Multi-Agent Workflow...", expanded=True)
            try:
                def _on_progress(node: str, msg: str) -> None:
                    status_box.write(f"**`{node}`**: {msg}")

                if trigger_n8n_start:
                    n8n_res = N8NClient().trigger_generation_webhook(
                        {
                            "subject": subject.strip(),
                            "topics": topics.strip(),
                            "detail_level": detail_level,
                            "difficulty": difficulty,
                            "num_questions": num_questions,
                            "question_types": question_types,
                            "selected_doc_ids": selected_docs,
                        }
                    )
                    status_box.write(f"**n8n Webhook:** {n8n_res.get('status')} — {n8n_res.get('message', 'OK')}")

                runner = WorkflowRunner(db=db, progress_callback=_on_progress)
                result = runner.run_generation(
                    subject=subject.strip(),
                    topics=topics.strip(),
                    detail_level=detail_level,
                    difficulty=difficulty,
                    num_questions=num_questions,
                    question_types=question_types or ["mcq", "true_false", "short_answer"],
                    selected_doc_ids=selected_docs,
                )
                st.session_state["active_generation_id"] = result["id"]
                status_box.update(label="Generation completed & queued for Teacher Approval!", state="complete")
                st.success(f"Generation `{result['id'][:8]}` finished. Review and approve it on **Review and Approval**.")
            except Exception as exc:
                status_box.update(label="Generation failed", state="error")
                st.error(f"Workflow execution error: {exc}")

    st.divider()
    st.subheader("Generated Study Notes & Citations")
    gen = select_generation_dropdown(db, "notes_page")
    if gen:
        st.markdown(gen.get("notes_markdown") or "_No notes generated._")
        with st.expander("Source Citations & Retrieved Evidence Passages", expanded=False):
            cits = gen.get("citations") or []
            if cits:
                st.write("**Verified Citations Used:**")
                for c in cits:
                    st.code(c, language=None)
            passages = gen.get("retrieved_passages") or []
            for idx, p in enumerate(passages, start=1):
                st.markdown(f"**Evidence #{idx}** `{p.get('citation')}` (similarity: `{p.get('similarity', 0):.3f}`)")
                st.caption(p.get("text", ""))
