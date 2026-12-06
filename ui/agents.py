"""Page 5: CrewAI Agent Activity, A2A Specialist Verification & LangGraph Trace."""

from __future__ import annotations

import streamlit as st

from database.db import DatabaseManager
from ui.shared import select_generation_dropdown


def render_agents_page(db: DatabaseManager) -> None:
    st.title("Agent Activity & A2A Specialist Communication")
    st.write("Inspect outputs from all three CrewAI agents, the standalone FastAPI A2A Specialist, and LangGraph transitions.")

    gen = select_generation_dropdown(db, "agents_page")
    if not gen:
        return

    agent_outputs = gen.get("agent_outputs") or {}
    reviewer = gen.get("reviewer_feedback") or {}
    a2a = gen.get("a2a_verification") or {}
    trace = gen.get("workflow_trace") or []

    st.subheader("Three Collaborating CrewAI Agents")
    c1, c2, c3 = st.columns(3)

    with c1:
        ca = agent_outputs.get("content_analyst") or {}
        with st.container(border=True):
            st.markdown("### 1. Content Analyst")
            st.caption(ca.get("role", "Senior Academic Content Analyst"))
            st.metric("Notes Length (chars)", ca.get("char_count", len(gen.get("notes_markdown") or "")))
            if ca.get("notes_preview"):
                st.text_area("Preview", ca["notes_preview"], height=160, disabled=True)

    with c2:
        qc = agent_outputs.get("quiz_creator") or {}
        with st.container(border=True):
            st.markdown("### 2. Quiz Creator")
            st.caption(qc.get("role", "Assessment & Quiz Design Specialist"))
            st.metric("Questions Created", qc.get("question_count", len(gen.get("quiz") or [])))
            st.write("**Types:**", ", ".join(qc.get("question_types") or []) or "N/A")
            st.write("**Revision Iteration:**", qc.get("revision_iteration", gen.get("revision_count", 0)))

    with c3:
        ar = agent_outputs.get("accuracy_reviewer") or {}
        with st.container(border=True):
            st.markdown("### 3. Accuracy Reviewer")
            st.caption(ar.get("role", "Academic Fact-Checker & Quality Reviewer"))
            st.metric("Accuracy Score", f"{reviewer.get('overall_accuracy_score', 0.0):.2f}")
            st.write("**Reviewer Approved:**", "✅ Yes" if reviewer.get("approved") else "❌ No")
            if reviewer.get("summary"):
                st.info(reviewer["summary"])

    st.divider()
    st.subheader("A2A Specialist Service Communication (JSON-RPC 2.0)")
    if not a2a:
        st.info("No A2A communication recorded for this run.")
    else:
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.write("**Service Reachable:**", "🟢 Yes" if a2a.get("reachable") else "🔴 No")
            st.write("**A2A Task ID:**", f"`{a2a.get('task_id', 'N/A')}`")
            st.write("**Task State:**", f"`{a2a.get('task_state', 'N/A')}`")
            st.write("**RPC Request ID:**", f"`{a2a.get('rpc_request_id', 'N/A')}`")
            card = a2a.get("agent_card") or {}
            if card:
                st.write("**Agent Card:**", f"{card.get('name')} (`{card.get('endpoint')}`)")
        with col_b:
            report = a2a.get("report") or {}
            if a2a.get("error"):
                st.error(a2a["error"])
            if report:
                st.json(report)

    st.divider()
    st.subheader("LangGraph Workflow Execution Trace")
    if trace:
        for step in trace:
            node = step.get("node", "node")
            status = step.get("status", "info")
            msg = step.get("message", "")
            ts = str(step.get("timestamp", ""))[:19].replace("T", " ")
            st.markdown(f"- `{ts}` · **`{node}`** (`{status}`) — {msg}")
    else:
        st.info("No workflow trace events recorded.")
