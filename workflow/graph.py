"""LangGraph StateGraph assembly and execution runner."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from a2a_service.client import A2AClient
from agents.crew import StudyMaterialCrew
from automation.email_service import EmailService
from automation.n8n_client import N8NClient
from config import get_settings
from database.db import DatabaseManager, get_db
from rag.retriever import RAGRetriever
from workflow.nodes import WorkflowNodes
from workflow.state import WorkflowState


def _route_after_rag(state: WorkflowState) -> str:
    if state.get("next_action") == "insufficient_evidence":
        return "missing_evidence_handler"
    return "content_analyst"


def _route_after_conflict(state: WorkflowState) -> str:
    action = state.get("next_action")
    if action == "revise":
        return "prepare_revision"
    if action == "escalate_human":
        return "escalate_to_human"
    return "human_approval"


def _route_after_human_decision(state: WorkflowState) -> str:
    decision = (state.get("approval_status") or "pending").lower()
    if decision == "approved":
        return "n8n_automation"
    return "completion"


def build_generation_graph(nodes: WorkflowNodes):
    """Build the LangGraph workflow from Document Processing through Conflict Resolution to HITL Gate."""
    graph = StateGraph(WorkflowState)

    graph.add_node("document_processing", nodes.document_processing)
    graph.add_node("rag_retrieval", nodes.rag_retrieval)
    graph.add_node("missing_evidence_handler", nodes.missing_evidence_handler)
    graph.add_node("content_analyst", nodes.content_analyst)
    graph.add_node("quiz_creator", nodes.quiz_creator)
    graph.add_node("accuracy_reviewer", nodes.accuracy_reviewer)
    graph.add_node("a2a_verification", nodes.a2a_verification)
    graph.add_node("conflict_detection", nodes.conflict_detection)
    graph.add_node("prepare_revision", nodes.prepare_revision)
    graph.add_node("escalate_to_human", nodes.escalate_to_human)
    graph.add_node("human_approval", nodes.human_approval_gate)

    graph.add_edge(START, "document_processing")
    graph.add_edge("document_processing", "rag_retrieval")
    graph.add_conditional_edges(
        "rag_retrieval",
        _route_after_rag,
        {
            "missing_evidence_handler": "missing_evidence_handler",
            "content_analyst": "content_analyst",
        },
    )
    graph.add_edge("missing_evidence_handler", "human_approval")

    graph.add_edge("content_analyst", "quiz_creator")
    graph.add_edge("quiz_creator", "accuracy_reviewer")
    graph.add_edge("accuracy_reviewer", "a2a_verification")
    graph.add_edge("a2a_verification", "conflict_detection")

    graph.add_conditional_edges(
        "conflict_detection",
        _route_after_conflict,
        {
            "prepare_revision": "prepare_revision",
            "escalate_to_human": "escalate_to_human",
            "human_approval": "human_approval",
        },
    )
    graph.add_edge("prepare_revision", "content_analyst")
    graph.add_edge("escalate_to_human", "human_approval")
    graph.add_edge("human_approval", END)

    return graph.compile()


def build_post_approval_graph(nodes: WorkflowNodes):
    """Build the LangGraph post-approval delivery workflow (HITL Decision -> n8n -> Email -> Completion)."""
    graph = StateGraph(WorkflowState)

    graph.add_node("human_approval", nodes.human_approval_gate)
    graph.add_node("n8n_automation", nodes.n8n_automation)
    graph.add_node("email_delivery", nodes.email_delivery)
    graph.add_node("completion", nodes.completion)

    graph.add_edge(START, "human_approval")
    graph.add_conditional_edges(
        "human_approval",
        _route_after_human_decision,
        {
            "n8n_automation": "n8n_automation",
            "completion": "completion",
        },
    )
    graph.add_edge("n8n_automation", "email_delivery")
    graph.add_edge("email_delivery", "completion")
    graph.add_edge("completion", END)

    return graph.compile()


class WorkflowRunner:
    """High-level coordinator persisting LangGraph state transitions to SQLite."""

    def __init__(
        self,
        *,
        db: Optional[DatabaseManager] = None,
        retriever: Optional[RAGRetriever] = None,
        crew: Optional[StudyMaterialCrew] = None,
        a2a_client: Optional[A2AClient] = None,
        n8n_client: Optional[N8NClient] = None,
        email_service: Optional[EmailService] = None,
        progress_callback: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.settings = get_settings()
        self.db = db or get_db()
        self.nodes = WorkflowNodes(
            db=self.db,
            retriever=retriever,
            crew=crew,
            a2a_client=a2a_client,
            n8n_client=n8n_client,
            email_service=email_service,
            progress_callback=progress_callback,
        )

    def run_generation(
        self,
        *,
        subject: str,
        topics: str,
        detail_level: str = "standard",
        difficulty: str = "medium",
        num_questions: int = 5,
        question_types: Optional[List[str]] = None,
        selected_doc_ids: Optional[List[str]] = None,
        revision_feedback: str = "",
        generation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute the LangGraph generation + verification + conflict workflow up to HITL gate."""
        q_types = question_types or ["mcq", "true_false", "short_answer"]
        if generation_id:
            gen = self.db.get_generation(generation_id)
            if not gen:
                raise ValueError(f"Generation '{generation_id}' not found.")
        else:
            gen = self.db.create_generation(
                subject=subject,
                topics=topics,
                detail_level=detail_level,
                difficulty=difficulty,
                num_questions=num_questions,
                question_types=q_types,
                selected_doc_ids=selected_doc_ids or [],
            )

        gen_id = gen["id"]
        initial_state: WorkflowState = {
            "generation_id": gen_id,
            "subject": subject,
            "topics": topics,
            "detail_level": detail_level,
            "difficulty": difficulty,
            "num_questions": num_questions,
            "question_types": q_types,
            "selected_doc_ids": selected_doc_ids or [],
            "revision_count": 0,
            "max_revisions": self.settings.max_revision_count,
            "revision_feedback": revision_feedback,
            "approval_status": "pending",
            "workflow_trace": list(gen.get("workflow_trace") or []),
        }

        compiled = build_generation_graph(self.nodes)
        try:
            final_state = compiled.invoke(initial_state)
        except Exception as exc:
            self.db.update_generation(
                gen_id,
                status="failed",
                workflow_trace=initial_state["workflow_trace"]
                + [{"node": "workflow", "status": "failed", "message": str(exc)}],
            )
            raise

        updated = self.db.update_generation(
            gen_id,
            status="pending_approval",
            approval_status=final_state.get("approval_status", "pending"),
            revision_count=int(final_state.get("revision_count") or 0),
            retrieved_passages=final_state.get("retrieved_passages") or [],
            notes_markdown=final_state.get("notes_markdown") or "",
            quiz=final_state.get("quiz") or [],
            citations=final_state.get("citations") or [],
            agent_outputs=final_state.get("agent_outputs") or {},
            reviewer_feedback=final_state.get("reviewer_feedback") or {},
            a2a_verification=final_state.get("a2a_verification") or {},
            conflicts=final_state.get("conflicts") or [],
            workflow_trace=final_state.get("workflow_trace") or [],
        )
        return updated

    def submit_human_decision(
        self,
        *,
        generation_id: str,
        decision: str,
        teacher_comments: str,
        approved_by: str,
        pin: Optional[str] = None,
        recipient_email: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record teacher decision; if approved, run n8n + SMTP; if revision_requested, re-run."""
        updated = self.db.record_human_decision(
            gen_id=generation_id,
            decision=decision,
            teacher_comments=teacher_comments,
            approved_by=approved_by,
            pin=pin,
        )

        normalized = updated["approval_status"]
        if normalized == "revision_requested":
            return self.run_generation(
                subject=updated["subject"],
                topics=updated["topics"],
                detail_level=updated["detail_level"],
                difficulty=updated["difficulty"],
                num_questions=updated["num_questions"],
                question_types=updated["question_types"],
                selected_doc_ids=updated["selected_doc_ids"],
                revision_feedback=f"Teacher Revision Request ({approved_by}): {teacher_comments}",
                generation_id=generation_id,
            )

        post_state: WorkflowState = {
            "generation_id": generation_id,
            "subject": updated["subject"],
            "topics": updated["topics"],
            "notes_markdown": updated["notes_markdown"],
            "quiz": updated["quiz"],
            "citations": updated["citations"],
            "approval_status": normalized,
            "teacher_comments": teacher_comments,
            "approved_by": approved_by,
            "recipient_email": recipient_email or self.settings.email_default_recipient,
            "workflow_trace": updated["workflow_trace"],
        }

        compiled_post = build_post_approval_graph(self.nodes)
        final_post = compiled_post.invoke(post_state)

        return self.db.update_generation(
            generation_id,
            status=final_post.get("status", normalized),
            n8n_result=final_post.get("n8n_result") or {},
            final_output=final_post.get("final_output") or updated.get("final_output") or {},
            workflow_trace=final_post.get("workflow_trace") or updated["workflow_trace"],
        )
