"""SQLite persistence for uploaded documents, generations, approvals, and email logs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import get_settings


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False, default=str)


def _json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class DatabaseManager:
    """Thread-safe SQLite manager for the Study Material & Quiz Generator."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path else settings.database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    file_path TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS generations (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    topics TEXT NOT NULL,
                    detail_level TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    num_questions INTEGER NOT NULL,
                    question_types_json TEXT NOT NULL DEFAULT '[]',
                    selected_doc_ids_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'running',
                    revision_count INTEGER NOT NULL DEFAULT 0,
                    retrieved_passages_json TEXT NOT NULL DEFAULT '[]',
                    notes_markdown TEXT NOT NULL DEFAULT '',
                    quiz_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    agent_outputs_json TEXT NOT NULL DEFAULT '{}',
                    reviewer_feedback_json TEXT NOT NULL DEFAULT '{}',
                    a2a_verification_json TEXT NOT NULL DEFAULT '{}',
                    conflicts_json TEXT NOT NULL DEFAULT '[]',
                    workflow_trace_json TEXT NOT NULL DEFAULT '[]',
                    approval_status TEXT NOT NULL DEFAULT 'pending',
                    teacher_comments TEXT NOT NULL DEFAULT '',
                    approved_by TEXT NOT NULL DEFAULT '',
                    approved_at TEXT,
                    final_output_json TEXT NOT NULL DEFAULT '{}',
                    n8n_result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS email_logs (
                    id TEXT PRIMARY KEY,
                    generation_id TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message_id TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT 'smtp',
                    n8n_execution_id TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    details_json TEXT NOT NULL DEFAULT '{}',
                    sent_at TEXT NOT NULL,
                    verified_at TEXT,
                    FOREIGN KEY (generation_id) REFERENCES generations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS workflow_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    generation_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (generation_id) REFERENCES generations(id) ON DELETE CASCADE
                );
                """
            )

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def add_document(
        self,
        *,
        filename: str,
        file_type: str,
        file_size_bytes: int,
        page_count: int,
        chunk_count: int,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        record_id = doc_id or str(uuid.uuid4())
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, file_type, file_size_bytes, page_count,
                    chunk_count, file_path, uploaded_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    filename,
                    file_type,
                    file_size_bytes,
                    page_count,
                    chunk_count,
                    file_path,
                    now,
                    _json_dumps(metadata or {}),
                ),
            )
        return self.get_document(record_id)  # type: ignore[return-value]

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_filename(self, filename: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ? ORDER BY uploaded_at DESC LIMIT 1",
                (filename,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        return [self._row_to_document(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self.connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "file_type": row["file_type"],
            "file_size_bytes": row["file_size_bytes"],
            "page_count": row["page_count"],
            "chunk_count": row["chunk_count"],
            "file_path": row["file_path"],
            "uploaded_at": row["uploaded_at"],
            "metadata": _json_loads(row["metadata_json"], {}),
        }

    # ------------------------------------------------------------------
    # Generations
    # ------------------------------------------------------------------
    def create_generation(
        self,
        *,
        subject: str,
        topics: str,
        detail_level: str = "standard",
        difficulty: str = "medium",
        num_questions: int = 5,
        question_types: Optional[List[str]] = None,
        selected_doc_ids: Optional[List[str]] = None,
        generation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        gen_id = generation_id or str(uuid.uuid4())
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO generations (
                    id, subject, topics, detail_level, difficulty, num_questions,
                    question_types_json, selected_doc_ids_json, status, approval_status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', 'pending', ?, ?)
                """,
                (
                    gen_id,
                    subject,
                    topics,
                    detail_level,
                    difficulty,
                    num_questions,
                    _json_dumps(question_types or ["mcq", "true_false", "short_answer"]),
                    _json_dumps(selected_doc_ids or []),
                    now,
                    now,
                ),
            )
        return self.get_generation(gen_id)  # type: ignore[return-value]

    def update_generation(self, gen_id: str, **fields: Any) -> Dict[str, Any]:
        json_field_map = {
            "question_types": "question_types_json",
            "selected_doc_ids": "selected_doc_ids_json",
            "retrieved_passages": "retrieved_passages_json",
            "quiz": "quiz_json",
            "citations": "citations_json",
            "agent_outputs": "agent_outputs_json",
            "reviewer_feedback": "reviewer_feedback_json",
            "a2a_verification": "a2a_verification_json",
            "conflicts": "conflicts_json",
            "workflow_trace": "workflow_trace_json",
            "final_output": "final_output_json",
            "n8n_result": "n8n_result_json",
        }
        direct_fields = {
            "subject",
            "topics",
            "detail_level",
            "difficulty",
            "num_questions",
            "status",
            "revision_count",
            "notes_markdown",
            "approval_status",
            "teacher_comments",
            "approved_by",
            "approved_at",
        }

        assignments: List[str] = ["updated_at = ?"]
        values: List[Any] = [utc_now_iso()]

        for key, value in fields.items():
            if key in json_field_map:
                assignments.append(f"{json_field_map[key]} = ?")
                values.append(_json_dumps(value))
            elif key in direct_fields:
                assignments.append(f"{key} = ?")
                values.append(value)

        values.append(gen_id)
        sql = f"UPDATE generations SET {', '.join(assignments)} WHERE id = ?"
        with self.connection() as conn:
            conn.execute(sql, values)
        updated = self.get_generation(gen_id)
        if not updated:
            raise ValueError(f"Generation '{gen_id}' not found")
        return updated

    def record_human_decision(
        self,
        *,
        gen_id: str,
        decision: str,
        teacher_comments: str,
        approved_by: str,
        pin: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Authorize and persist a teacher's approval, rejection, or revision request."""
        settings = get_settings()
        if settings.teacher_approval_pin and pin != settings.teacher_approval_pin:
            raise PermissionError("Invalid teacher approval PIN. Unauthorized approval blocked.")

        normalized = decision.strip().lower()
        if normalized not in {"approved", "rejected", "revision_requested"}:
            raise ValueError(f"Unsupported approval decision: {decision}")

        gen = self.get_generation(gen_id)
        if not gen:
            raise ValueError(f"Generation '{gen_id}' not found")

        now = utc_now_iso()
        final_output: Dict[str, Any] = gen.get("final_output") or {}
        if normalized == "approved":
            final_output = {
                "generation_id": gen_id,
                "subject": gen["subject"],
                "topics": gen["topics"],
                "notes_markdown": gen["notes_markdown"],
                "quiz": gen["quiz"],
                "citations": gen["citations"],
                "approved_by": approved_by,
                "approved_at": now,
                "teacher_comments": teacher_comments,
            }

        status_map = {
            "approved": "approved",
            "rejected": "rejected",
            "revision_requested": "revision_requested",
        }
        return self.update_generation(
            gen_id,
            approval_status=normalized,
            status=status_map[normalized],
            teacher_comments=teacher_comments,
            approved_by=approved_by,
            approved_at=now,
            final_output=final_output,
        )

    def get_generation(self, gen_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM generations WHERE id = ?", (gen_id,)).fetchone()
        return self._row_to_generation(row) if row else None

    def list_generations(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM generations ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_generation(r) for r in rows]

    @staticmethod
    def _row_to_generation(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "subject": row["subject"],
            "topics": row["topics"],
            "detail_level": row["detail_level"],
            "difficulty": row["difficulty"],
            "num_questions": row["num_questions"],
            "question_types": _json_loads(row["question_types_json"], []),
            "selected_doc_ids": _json_loads(row["selected_doc_ids_json"], []),
            "status": row["status"],
            "revision_count": row["revision_count"],
            "retrieved_passages": _json_loads(row["retrieved_passages_json"], []),
            "notes_markdown": row["notes_markdown"],
            "quiz": _json_loads(row["quiz_json"], []),
            "citations": _json_loads(row["citations_json"], []),
            "agent_outputs": _json_loads(row["agent_outputs_json"], {}),
            "reviewer_feedback": _json_loads(row["reviewer_feedback_json"], {}),
            "a2a_verification": _json_loads(row["a2a_verification_json"], {}),
            "conflicts": _json_loads(row["conflicts_json"], []),
            "workflow_trace": _json_loads(row["workflow_trace_json"], []),
            "approval_status": row["approval_status"],
            "teacher_comments": row["teacher_comments"],
            "approved_by": row["approved_by"],
            "approved_at": row["approved_at"],
            "final_output": _json_loads(row["final_output_json"], {}),
            "n8n_result": _json_loads(row["n8n_result_json"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # ------------------------------------------------------------------
    # Email Logs
    # ------------------------------------------------------------------
    def add_email_log(
        self,
        *,
        generation_id: str,
        recipient: str,
        subject: str,
        status: str,
        message_id: str = "",
        provider: str = "smtp",
        n8n_execution_id: str = "",
        error_message: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        log_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO email_logs (
                    id, generation_id, recipient, subject, status, message_id,
                    provider, n8n_execution_id, error_message, details_json, sent_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    generation_id,
                    recipient,
                    subject,
                    status,
                    message_id,
                    provider,
                    n8n_execution_id,
                    error_message,
                    _json_dumps(details or {}),
                    now,
                ),
            )
        return self.get_email_log(log_id)  # type: ignore[return-value]

    def mark_email_verified(self, log_id: str, details: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        existing = self.get_email_log(log_id)
        if not existing:
            return None
        merged_details = {**existing.get("details", {}), **(details or {})}
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE email_logs
                SET status = 'inbox_verified', verified_at = ?, details_json = ?
                WHERE id = ?
                """,
                (now, _json_dumps(merged_details), log_id),
            )
        return self.get_email_log(log_id)

    def get_email_log(self, log_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM email_logs WHERE id = ?", (log_id,)).fetchone()
        return self._row_to_email_log(row) if row else None

    def list_email_logs(self, generation_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            if generation_id:
                rows = conn.execute(
                    "SELECT * FROM email_logs WHERE generation_id = ? ORDER BY sent_at DESC",
                    (generation_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM email_logs ORDER BY sent_at DESC").fetchall()
        return [self._row_to_email_log(r) for r in rows]

    @staticmethod
    def _row_to_email_log(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "generation_id": row["generation_id"],
            "recipient": row["recipient"],
            "subject": row["subject"],
            "status": row["status"],
            "message_id": row["message_id"],
            "provider": row["provider"],
            "n8n_execution_id": row["n8n_execution_id"],
            "error_message": row["error_message"],
            "details": _json_loads(row["details_json"], {}),
            "sent_at": row["sent_at"],
            "verified_at": row["verified_at"],
        }

    # ------------------------------------------------------------------
    # Workflow Events
    # ------------------------------------------------------------------
    def add_workflow_event(
        self,
        *,
        generation_id: str,
        node_name: str,
        status: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO workflow_events (generation_id, node_name, status, message, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (generation_id, node_name, status, message, _json_dumps(payload or {}), utc_now_iso()),
            )

    def list_workflow_events(self, generation_id: str) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM workflow_events WHERE generation_id = ? ORDER BY id ASC",
                (generation_id,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "generation_id": r["generation_id"],
                "node_name": r["node_name"],
                "status": r["status"],
                "message": r["message"],
                "payload": _json_loads(r["payload_json"], {}),
                "created_at": r["created_at"],
            }
            for r in rows
        ]


def get_db(db_path: Optional[Path] = None) -> DatabaseManager:
    """Return a DatabaseManager instance."""
    return DatabaseManager(db_path=db_path)
