"""Page 4: Generate & Inspect Quizzes."""

from __future__ import annotations

import streamlit as st

from config import get_settings
from database.db import DatabaseManager
from ui.shared import render_quiz_cards, select_generation_dropdown
from workflow.graph import WorkflowRunner


def render_quiz_page(db: DatabaseManager) -> None:
    st.title("Generate Quiz")
    st.write("Configure difficulty, question count, and question types grounded in your uploaded materials.")

    docs = db.list_documents()
    settings = get_settings()

    if not settings.has_llm_credentials():
        st.warning("Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` to run live quiz generation.")

    if docs:
        with st.expander("Generate New Quiz Set", expanded=False):
            with st.form("quiz_gen_form"):
                selected_docs = st.multiselect(
                    "Source Documents",
                    options=[d["id"] for d in docs],
                    default=[d["id"] for d in docs],
                    format_func=lambda did: next((x["filename"] for x in docs if x["id"] == did), did),
                )
                col1, col2 = st.columns(2)
                subject = col1.text_input("Subject", value="Computer Science")
                topics = col2.text_input("Topics", placeholder="e.g., Sorting algorithms, time complexity")

                c1, c2, c3 = st.columns(3)
                difficulty = c1.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
                num_questions = c2.slider("Number of Questions", 1, 20, 6)
                question_types = c3.multiselect(
                    "Question Types",
                    ["mcq", "true_false", "short_answer"],
                    default=["mcq", "true_false", "short_answer"],
                )
                go = st.form_submit_button("Generate Grounded Quiz", type="primary")

            if go:
                if not topics.strip():
                    st.error("Topics are required.")
                else:
                    try:
                        with st.spinner("Running multi-agent quiz pipeline & A2A verification..."):
                            runner = WorkflowRunner(db=db)
                            res = runner.run_generation(
                                subject=subject.strip(),
                                topics=topics.strip(),
                                detail_level="concise",
                                difficulty=difficulty,
                                num_questions=num_questions,
                                question_types=question_types or ["mcq"],
                                selected_doc_ids=selected_docs,
                            )
                        st.session_state["active_generation_id"] = res["id"]
                        st.success(f"Generated {len(res.get('quiz') or [])} verified question(s).")
                    except Exception as exc:
                        st.error(f"Quiz generation failed: {exc}")

    st.subheader("Inspect Generated Quiz")
    gen = select_generation_dropdown(db, "quiz_page")
    if gen:
        show_ans = st.toggle("Show Answers & Explanations", value=True)
        render_quiz_cards(gen.get("quiz") or [], show_answers=show_ans)
