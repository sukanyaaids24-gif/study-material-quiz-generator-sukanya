"""LangGraph node implementations connecting RAG, CrewAI, A2A, HITL, n8n, and Email."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from a2a_service.client import A2AClient, A2AClientError
from agents.crew import StudyMaterialCrew
from automation.email_service import EmailService
from automation.n8n_client import N8NClient
from config import get_settings
from database.db import DatabaseManager, get_db
from rag.retriever import RAGRetriever
from workflow.state import WorkflowState

CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_trace(
    state: WorkflowState,
    db: DatabaseManager,
    node_name: str,
    status: str,
    message: str,
    payload: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    trace = list(state.get("workflow_trace") or [])
    entry = {
        "node": node_name,
        "status": status,
        "message": message,
        "timestamp": _now_iso(),
    }
    trace.append(entry)
    gen_id = state.get("generation_id")
    if gen_id:
        db.add_workflow_event(
            generation_id=gen_id,
            node_name=node_name,
            status=status,
            message=message,
            payload=payload or {},
        )
    return trace


def _extract_all_citations(notes_markdown: str, quiz: List[Dict[str, Any]]) -> List[str]:
    found: set[str] = set()
    for fn, pg in CITATION_RE.findall(notes_markdown or ""):
        found.add(f"[Source: {fn.strip()}, Page: {int(pg)}]")
    for q in quiz or []:
        for fn, pg in CITATION_RE.findall(str(q.get("citation", ""))):
            found.add(f"[Source: {fn.strip()}, Page: {int(pg)}]")
    return sorted(found)


class WorkflowNodes:
    """Dependency-injected workflow node handlers for LangGraph."""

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
        self._retriever = retriever
        self.crew = crew or StudyMaterialCrew(settings=self.settings)
        self.a2a_client = a2a_client or A2AClient()
        self.n8n_client = n8n_client or N8NClient()
        self.email_service = email_service or EmailService(db=self.db)
        self.progress_callback = progress_callback

    @property
    def retriever(self) -> RAGRetriever:
        if self._retriever is None:
            self._retriever = RAGRetriever(db=self.db)
        return self._retriever

    def _notify(self, node: str, msg: str) -> None:
        if self.progress_callback:
            self.progress_callback(node, msg)

    def document_processing(self, state: WorkflowState) -> Dict[str, Any]:
        """Load metadata for selected uploaded documents."""
        self._notify("document_processing", "Validating uploaded documents...")
        all_docs = self.db.list_documents()
        selected_ids = state.get("selected_doc_ids") or []
        if selected_ids:
            docs = [d for d in all_docs if d["id"] in set(selected_ids)]
        else:
            docs = all_docs

        summary = ", ".join(f"{d['filename']} ({d['page_count']} pages, {d['chunk_count']} chunks)" for d in docs)
        msg = f"Loaded {len(docs)} document(s): {summary}" if docs else "No uploaded documents found."
        trace = _append_trace(state, self.db, "document_processing", "completed" if docs else "warning", msg)
        return {
            "uploaded_documents": docs,
            "extracted_text": summary,
            "workflow_trace": trace,
            "status": "running",
        }

    def rag_retrieval(self, state: WorkflowState) -> Dict[str, Any]:
        """Retrieve relevant passages from ChromaDB grounded in user topics."""
        self._notify("rag_retrieval", "Retrieving relevant evidence passages via Sentence Transformers + ChromaDB...")
        docs = state.get("uploaded_documents") or []
        if not docs:
            trace = _append_trace(
                state,
                self.db,
                "rag_retrieval",
                "failed",
                "No documents available for retrieval.",
            )
            return {
                "retrieved_passages": [],
                "evidence_block": "NO RETRIEVED PASSAGES FOUND.",
                "next_action": "insufficient_evidence",
                "workflow_trace": trace,
            }

        query = f"{state.get('subject', '')}: {state.get('topics', '')}".strip(": ")
        doc_ids = [d["id"] for d in docs]
        passages = self.retriever.retrieve(
            query=query,
            top_k=self.settings.top_k_retrieval,
            doc_ids=doc_ids,
        )
        passage_dicts = [p.to_dict() for p in passages]
        evidence_block = self.retriever.format_evidence_block(passages)

        if not passage_dicts:
            trace = _append_trace(
                state,
                self.db,
                "rag_retrieval",
                "warning",
                "Sufficient evidence was not found in ChromaDB for the requested topics.",
            )
            return {
                "retrieved_passages": [],
                "evidence_block": evidence_block,
                "next_action": "insufficient_evidence",
                "workflow_trace": trace,
            }

        trace = _append_trace(
            state,
            self.db,
            "rag_retrieval",
            "completed",
            f"Retrieved {len(passage_dicts)} grounded passage(s) from ChromaDB.",
            {"passage_count": len(passage_dicts)},
        )
        return {
            "retrieved_passages": passage_dicts,
            "evidence_block": evidence_block,
            "next_action": "proceed",
            "workflow_trace": trace,
        }

    def missing_evidence_handler(self, state: WorkflowState) -> Dict[str, Any]:
        """Handle cases where RAG returns zero relevant evidence without fabricating answers."""
        self._notify("missing_evidence_handler", "Insufficient evidence found; escalating to teacher.")
        topics = state.get("topics", "")
        msg = (
            f"Sufficient evidence was not found in the uploaded materials for '{topics}'. "
            "Please upload relevant documents or refine the topic query."
        )
        conflicts = list(state.get("conflicts") or [])
        conflicts.append(
            {
                "id": f"conf-{uuid.uuid4().hex[:8]}",
                "conflict_type": "missing_evidence",
                "severity": "high",
                "description": msg,
                "evidence_references": [],
                "status": "escalated_to_teacher",
                "resolution_note": "Blocked automatic generation because no supporting passages were retrieved.",
            }
        )
        trace = _append_trace(state, self.db, "missing_evidence_handler", "escalated", msg)
        return {
            "notes_markdown": f"## Insufficient Evidence\n\n{msg}",
            "quiz": [],
            "citations": [],
            "conflicts": conflicts,
            "next_action": "escalate_human",
            "approval_status": "pending",
            "status": "pending_approval",
            "workflow_trace": trace,
        }

    def content_analyst(self, state: WorkflowState) -> Dict[str, Any]:
        """Run CrewAI Agent 1 (Content Analyst)."""
        self._notify("content_analyst", "Content Analyst agent is synthesizing cited study notes...")
        result = self.crew.run_content_analyst(
            subject=state.get("subject", ""),
            topics=state.get("topics", ""),
            detail_level=state.get("detail_level", "standard"),
            evidence_block=state.get("evidence_block", ""),
            revision_feedback=state.get("revision_feedback", ""),
        )
        notes_md = result["notes_markdown"]
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["content_analyst"] = {
            "role": result["role"],
            "notes_preview": notes_md[:600],
            "char_count": len(notes_md),
            "revision_iteration": state.get("revision_count", 0),
        }
        trace = _append_trace(
            state,
            self.db,
            "content_analyst",
            "completed",
            f"Generated {len(notes_md)} chars of structured study notes.",
        )
        return {
            "notes_markdown": notes_md,
            "agent_outputs": agent_outputs,
            "workflow_trace": trace,
        }

    def quiz_creator(self, state: WorkflowState) -> Dict[str, Any]:
        """Run CrewAI Agent 2 (Quiz Creator)."""
        self._notify("quiz_creator", "Quiz Creator agent is generating grounded assessment items...")
        result = self.crew.run_quiz_creator(
            subject=state.get("subject", ""),
            topics=state.get("topics", ""),
            difficulty=state.get("difficulty", "medium"),
            num_questions=int(state.get("num_questions", 5)),
            question_types=list(state.get("question_types") or ["mcq", "true_false", "short_answer"]),
            evidence_block=state.get("evidence_block", ""),
            notes_markdown=state.get("notes_markdown", ""),
            revision_feedback=state.get("revision_feedback", ""),
        )
        quiz = result["quiz"]
        citations = _extract_all_citations(state.get("notes_markdown", ""), quiz)
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["quiz_creator"] = {
            "role": result["role"],
            "question_count": len(quiz),
            "question_types": sorted({q.get("type", "") for q in quiz}),
            "revision_iteration": state.get("revision_count", 0),
        }
        trace = _append_trace(
            state,
            self.db,
            "quiz_creator",
            "completed",
            f"Generated {len(quiz)} quiz question(s) with {len(citations)} unique citation(s).",
        )
        return {
            "quiz": quiz,
            "citations": citations,
            "agent_outputs": agent_outputs,
            "workflow_trace": trace,
        }

    def accuracy_reviewer(self, state: WorkflowState) -> Dict[str, Any]:
        """Run CrewAI Agent 3 (Accuracy Reviewer)."""
        self._notify("accuracy_reviewer", "Accuracy Reviewer agent is auditing notes and quiz items...")
        feedback = self.crew.run_accuracy_reviewer(
            subject=state.get("subject", ""),
            topics=state.get("topics", ""),
            notes_markdown=state.get("notes_markdown", ""),
            quiz=list(state.get("quiz") or []),
            evidence_block=state.get("evidence_block", ""),
        )
        agent_outputs = dict(state.get("agent_outputs") or {})
        agent_outputs["accuracy_reviewer"] = {
            "role": feedback["role"],
            "approved": feedback["approved"],
            "overall_accuracy_score": feedback["overall_accuracy_score"],
            "summary": feedback["summary"],
        }
        trace = _append_trace(
            state,
            self.db,
            "accuracy_reviewer",
            "completed" if feedback["approved"] else "flagged",
            f"Reviewer approved={feedback['approved']} (score={feedback['overall_accuracy_score']:.2f}).",
        )
        return {
            "reviewer_feedback": feedback,
            "agent_outputs": agent_outputs,
            "workflow_trace": trace,
        }

    def a2a_verification(self, state: WorkflowState) -> Dict[str, Any]:
        """Call the external FastAPI A2A Specialist service via JSON-RPC 2.0."""
        self._notify("a2a_verification", "Dispatching verification request to standalone A2A Specialist service...")
        try:
            a2a_resp = self.a2a_client.verify_content(
                subject=state.get("subject", ""),
                topics=state.get("topics", ""),
                notes_markdown=state.get("notes_markdown", ""),
                quiz=list(state.get("quiz") or []),
                passages=list(state.get("retrieved_passages") or []),
                reviewer_feedback=dict(state.get("reviewer_feedback") or {}),
            )
            report = a2a_resp.get("report") or {}
            trace = _append_trace(
                state,
                self.db,
                "a2a_verification",
                "completed",
                f"A2A Specialist task {a2a_resp.get('task_id')} returned status={report.get('verification_status')}.",
                {"task_id": a2a_resp.get("task_id")},
            )
            return {
                "a2a_verification": {
                    "reachable": True,
                    **a2a_resp,
                },
                "workflow_trace": trace,
            }
        except A2AClientError as exc:
            err_msg = str(exc)
            trace = _append_trace(
                state,
                self.db,
                "a2a_verification",
                "failed",
                f"A2A Specialist service unavailable/error: {err_msg}",
            )
            return {
                "a2a_verification": {
                    "reachable": False,
                    "error": err_msg,
                    "report": {
                        "verification_status": "service_unavailable",
                        "flagged_issues": [
                            {
                                "item_id": "a2a_service",
                                "severity": "high",
                                "issue_type": "a2a_unavailable",
                                "reason": err_msg,
                                "evidence_references": [],
                                "recommended_action": "Start FastAPI A2A specialist service on port 8001.",
                            }
                        ],
                        "passage_contradictions": [],
                        "agrees_with_reviewer": False,
                        "disagreement_reason": "A2A service could not be reached for independent verification.",
                    },
                },
                "workflow_trace": trace,
            }

    def conflict_detection(self, state: WorkflowState) -> Dict[str, Any]:
        """Detect conflicts across CrewAI Reviewer, A2A Specialist, and retrieved passages."""
        self._notify("conflict_detection", "Evaluating reviewer feedback and A2A verification for conflicts...")
        reviewer = dict(state.get("reviewer_feedback") or {})
        a2a = dict(state.get("a2a_verification") or {})
        report = dict(a2a.get("report") or {})

        rev_count = int(state.get("revision_count") or 0)
        max_rev = int(state.get("max_revisions") or self.settings.max_revision_count)

        conflicts: List[Dict[str, Any]] = []
        revision_notes: List[str] = []
        a2a_unreachable = not bool(a2a.get("reachable", True))

        # 1. Accuracy Reviewer rejections / incorrect answers / unsupported claims
        if not reviewer.get("approved", False):
            for rq in reviewer.get("rejected_questions") or []:
                conflicts.append(
                    {
                        "id": f"conf-{uuid.uuid4().hex[:8]}",
                        "conflict_type": "unsupported_question",
                        "severity": "high",
                        "source": "Accuracy Reviewer",
                        "description": f"Question {rq.get('id', '?')} rejected: {rq.get('reason', '')}",
                        "evidence_references": [rq.get("evidence_citation", "")] if rq.get("evidence_citation") else [],
                        "status": "open",
                    }
                )
            for ia in reviewer.get("incorrect_answers") or []:
                conflicts.append(
                    {
                        "id": f"conf-{uuid.uuid4().hex[:8]}",
                        "conflict_type": "incorrect_answer",
                        "severity": "high",
                        "source": "Accuracy Reviewer",
                        "description": (
                            f"Question {ia.get('id', '?')} answer '{ia.get('given_answer', '')}' "
                            f"conflicts with evidence '{ia.get('expected_from_evidence', '')}'."
                        ),
                        "evidence_references": [],
                        "status": "open",
                    }
                )
            for ni in reviewer.get("notes_issues") or []:
                conflicts.append(
                    {
                        "id": f"conf-{uuid.uuid4().hex[:8]}",
                        "conflict_type": "notes_accuracy_issue",
                        "severity": "high",
                        "source": "Accuracy Reviewer",
                        "description": str(ni),
                        "evidence_references": [],
                        "status": "open",
                    }
                )
            for uc in reviewer.get("unsupported_claims") or []:
                conflicts.append(
                    {
                        "id": f"conf-{uuid.uuid4().hex[:8]}",
                        "conflict_type": "unsupported_claim",
                        "severity": "high",
                        "source": "Accuracy Reviewer",
                        "description": str(uc),
                        "evidence_references": [],
                        "status": "open",
                    }
                )
            if reviewer.get("revision_instructions"):
                revision_notes.append(f"Accuracy Reviewer: {reviewer['revision_instructions']}")
            if not conflicts:
                conflicts.append(
                    {
                        "id": f"conf-{uuid.uuid4().hex[:8]}",
                        "conflict_type": "reviewer_rejection",
                        "severity": "high",
                        "source": "Accuracy Reviewer",
                        "description": reviewer.get("summary") or "Accuracy Reviewer did not approve output.",
                        "evidence_references": [],
                        "status": "open",
                    }
                )
                if not revision_notes:
                    revision_notes.append(f"Accuracy Reviewer: {reviewer.get('summary', 'Fix flagged issues.')}")

        # 2. A2A Specialist flagged issues
        for issue in report.get("flagged_issues") or []:
            conflicts.append(
                {
                    "id": f"conf-{uuid.uuid4().hex[:8]}",
                    "conflict_type": str(issue.get("issue_type") or "a2a_flagged_issue"),
                    "severity": str(issue.get("severity") or "high"),
                    "source": "A2A Specialist",
                    "description": f"[{issue.get('item_id', 'item')}] {issue.get('reason', '')}",
                    "evidence_references": list(issue.get("evidence_references") or []),
                    "status": "open",
                }
            )
            if issue.get("severity") == "high" and issue.get("issue_type") != "a2a_unavailable":
                revision_notes.append(f"A2A Specialist ({issue.get('item_id')}): {issue.get('reason')}")

        # 3. Disagreement between CrewAI Reviewer and A2A Specialist
        if report and report.get("agrees_with_reviewer") is False:
            reason = report.get("disagreement_reason") or "CrewAI Accuracy Reviewer and A2A Specialist disagreed."
            conflicts.append(
                {
                    "id": f"conf-{uuid.uuid4().hex[:8]}",
                    "conflict_type": "reviewer_a2a_disagreement",
                    "severity": "high",
                    "source": "Cross-Agent Consensus",
                    "description": reason,
                    "evidence_references": list(report.get("evidence_references") or []),
                    "status": "open",
                }
            )
            revision_notes.append(f"Cross-Agent Disagreement: {reason}")

        # 4. Passage-level contradictions (source ambiguity -> always surface to teacher)
        for pc in report.get("passage_contradictions") or []:
            conflicts.append(
                {
                    "id": f"conf-{uuid.uuid4().hex[:8]}",
                    "conflict_type": "passage_contradiction",
                    "severity": "medium",
                    "source": "A2A Passage Contradiction Detector",
                    "description": (
                        f"Potential contradiction between {pc.get('passage_a')} and {pc.get('passage_b')}: "
                        f"{pc.get('reason')}"
                    ),
                    "evidence_references": [pc.get("passage_a", ""), pc.get("passage_b", "")],
                    "status": "escalated_to_teacher",
                }
            )

        high_conflicts = [c for c in conflicts if c.get("severity") == "high"]

        if a2a_unreachable:
            for c in conflicts:
                c["status"] = "escalated_to_teacher"
            next_action = "escalate_human"
            summary = "A2A Specialist service was unreachable; escalating unresolved verification to teacher."
        elif high_conflicts and rev_count < max_rev and revision_notes:
            for c in conflicts:
                if c["status"] == "open":
                    c["status"] = "revising"
            next_action = "revise"
            summary = f"Detected {len(high_conflicts)} high-severity conflict(s). Routing to revision #{rev_count + 1}."
        elif conflicts:
            for c in conflicts:
                c["status"] = "escalated_to_teacher"
            next_action = "escalate_human"
            summary = f"{len(conflicts)} conflict(s) remain unresolved; escalating to teacher review."
        else:
            next_action = "human_approval"
            summary = "No unresolved conflicts detected. Ready for teacher approval."

        trace = _append_trace(
            state,
            self.db,
            "conflict_detection",
            "warning" if conflicts else "completed",
            summary,
            {"conflict_count": len(conflicts), "next_action": next_action},
        )
        return {
            "conflicts": conflicts,
            "revision_feedback": "\n".join(revision_notes),
            "next_action": next_action,
            "workflow_trace": trace,
        }

    def prepare_revision(self, state: WorkflowState) -> Dict[str, Any]:
        """Increment revision counter and prepare agent revision feedback."""
        new_count = int(state.get("revision_count") or 0) + 1
        self._notify("prepare_revision", f"Starting revision cycle {new_count}...")
        trace = _append_trace(
            state,
            self.db,
            "prepare_revision",
            "revising",
            f"Revision cycle #{new_count} initiated based on reviewer/A2A feedback.",
        )
        return {
            "revision_count": new_count,
            "workflow_trace": trace,
        }

    def escalate_to_human(self, state: WorkflowState) -> Dict[str, Any]:
        """Mark generation as escalated for explicit teacher conflict resolution."""
        self._notify("escalate_to_human", "Escalating unresolved conflicts to Teacher Approval Dashboard.")
        trace = _append_trace(
            state,
            self.db,
            "escalate_to_human",
            "escalated",
            "Maximum revisions reached or source ambiguity detected; awaiting teacher decision.",
        )
        return {
            "approval_status": "pending",
            "status": "pending_approval",
            "workflow_trace": trace,
        }

    def human_approval_gate(self, state: WorkflowState) -> Dict[str, Any]:
        """Persist generated artifacts and pause workflow awaiting human teacher approval."""
        self._notify("human_approval", "Awaiting explicit teacher approval before automation/email.")
        approval_status = state.get("approval_status") or "pending"
        trace = _append_trace(
            state,
            self.db,
            "human_approval",
            "awaiting_human" if approval_status == "pending" else approval_status,
            f"Human approval status: {approval_status}.",
        )
        return {
            "approval_status": approval_status,
            "status": "pending_approval" if approval_status == "pending" else approval_status,
            "workflow_trace": trace,
        }

    def n8n_automation(self, state: WorkflowState) -> Dict[str, Any]:
        """Trigger n8n approval/delivery webhook after explicit human approval."""
        self._notify("n8n_automation", "Triggering n8n automation webhook...")
        if state.get("approval_status") != "approved":
            n8n_res = {
                "triggered": False,
                "status": "blocked_unapproved",
                "message": "n8n email workflow blocked without explicit teacher approval.",
            }
            trace = _append_trace(state, self.db, "n8n_automation", "blocked", n8n_res["message"])
            return {"n8n_result": n8n_res, "workflow_trace": trace}

        payload = {
            "generation_id": state.get("generation_id"),
            "subject": state.get("subject"),
            "topics": state.get("topics"),
            "approval_status": "approved",
            "approved_by": state.get("approved_by", "Teacher"),
            "approved_at": _now_iso(),
            "teacher_comments": state.get("teacher_comments", ""),
            "from_email": self.settings.email_from or self.settings.smtp_username,
            "recipient": state.get("recipient_email") or self.settings.email_default_recipient,
            "notes_markdown": state.get("notes_markdown", ""),
            "quiz": state.get("quiz", []),
            "citations": state.get("citations", []),
        }
        n8n_res = self.n8n_client.trigger_approval_webhook(payload)
        trace = _append_trace(
            state,
            self.db,
            "n8n_automation",
            "completed" if n8n_res.get("triggered") else "skipped",
            f"n8n webhook status={n8n_res.get('status')}: {n8n_res.get('message', 'OK')}",
            n8n_res,
        )
        return {"n8n_result": n8n_res, "workflow_trace": trace}

    def email_delivery(self, state: WorkflowState) -> Dict[str, Any]:
        """Send approved study notes & quiz via SMTP (blocked unless approved)."""
        self._notify("email_delivery", "Dispatching approved study pack via SMTP...")
        gen_id = str(state.get("generation_id") or "")
        recipient = str(state.get("recipient_email") or self.settings.email_default_recipient or "").strip()
        n8n_exec_id = str((state.get("n8n_result") or {}).get("execution_id") or "")

        if state.get("approval_status") != "approved":
            email_res = {"status": "blocked", "reason": "Not approved by human reviewer."}
            trace = _append_trace(state, self.db, "email_delivery", "blocked", email_res["reason"])
            return {"email_result": email_res, "workflow_trace": trace}

        if not recipient:
            email_res = {"status": "skipped", "reason": "No recipient email address specified."}
            trace = _append_trace(state, self.db, "email_delivery", "skipped", email_res["reason"])
            return {"email_result": email_res, "workflow_trace": trace}

        email_log = self.email_service.send_approved_generation(
            generation_id=gen_id,
            recipient=recipient,
            n8n_execution_id=n8n_exec_id,
        )
        trace = _append_trace(
            state,
            self.db,
            "email_delivery",
            email_log["status"],
            f"Email to {recipient}: status={email_log['status']}, message_id={email_log.get('message_id', '')}",
            {"email_log_id": email_log["id"], "status": email_log["status"]},
        )
        return {"email_result": email_log, "workflow_trace": trace}

    def completion(self, state: WorkflowState) -> Dict[str, Any]:
        """Finalize workflow execution and store final summary."""
        self._notify("completion", "Workflow completed.")
        approval_status = state.get("approval_status", "pending")
        final_output = {
            "generation_id": state.get("generation_id"),
            "subject": state.get("subject"),
            "topics": state.get("topics"),
            "approval_status": approval_status,
            "notes_markdown": state.get("notes_markdown", ""),
            "quiz": state.get("quiz", []),
            "citations": state.get("citations", []),
            "email_result": state.get("email_result", {}),
            "n8n_result": state.get("n8n_result", {}),
            "completed_at": _now_iso(),
        }
        trace = _append_trace(
            state,
            self.db,
            "completion",
            "completed",
            f"Workflow finalized with approval_status={approval_status}.",
        )
        return {
            "final_output": final_output,
            "status": approval_status,
            "workflow_trace": trace,
        }
