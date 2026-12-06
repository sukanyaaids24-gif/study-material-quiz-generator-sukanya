# Multi-Agent Study Material and Quiz Generator with RAG (Sukanya's Edition)

**Repository:** `study-material-quiz-generator-sukanya`  
**Maintainer / Author:** Sukanya (adapted with collaboration attribution from the original Multi-Agent Study Material & Quiz Generator reference implementation)

An end-to-end, evidence-grounded AI application that transforms uploaded course materials (`PDF`, `DOCX`, and `TXT`) into structured study notes and verified quizzes using **CrewAI**, **LangGraph**, **ChromaDB**, **Sentence Transformers**, **PyMuPDF**, a standalone **FastAPI A2A Specialist Service**, **n8n automation**, **SMTP/IMAP email delivery & verification**, and a **Streamlit** teacher dashboard.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Key Features](#key-features)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Agent Responsibilities](#agent-responsibilities)
6. [RAG Architecture](#rag-architecture)
7. [LangGraph Workflow & Conflict Resolution](#langgraph-workflow--conflict-resolution)
8. [A2A Specialist Service Protocol](#a2a-specialist-service-protocol)
9. [Human-in-the-Loop Approval](#human-in-the-loop-approval)
10. [n8n Workflow Automation](#n8n-workflow-automation)
11. [Real Email Delivery & Inbox Verification](#real-email-delivery--inbox-verification)
12. [Project Structure](#project-structure)
13. [Installation & Configuration](#installation--configuration)
14. [Running the Application](#running-the-application)
15. [Testing](#testing)
16. [Evidence & Screenshots](#evidence--screenshots)
17. [Known Limitations & Setup Prerequisites](#known-limitations--setup-prerequisites)

---

## Problem Statement

Students and instructors often work with large lecture PDFs, Word notes, and text handouts. Generating reliable study guides and practice quizzes manually is time-consuming, while naive LLM prompts frequently hallucinate facts or invent page citations.

This application solves that by combining:
- **Strict RAG grounding** (`[Source: filename.pdf, Page: N]` citations tied directly to extracted page chunks).
- **Multi-agent collaboration** (Content Analyst, Quiz Creator, Accuracy Reviewer in CrewAI).
- **Independent A2A verification** (a separate FastAPI JSON-RPC 2.0 specialist service auditing claims and citations).
- **Conflict detection & automatic revision loops** in LangGraph with bounded retries and human escalation.
- **Human-in-the-loop approval** preventing any unapproved content from being automated or emailed.

---

## Key Features

- **Multi-format Document Ingestion**: Extracts text with page boundaries from `.pdf` (PyMuPDF), `.docx` (`python-docx`), and `.txt`.
- **Local Vector RAG**: Splits pages with `RecursiveCharacterTextSplitter`, embeds locally with `sentence-transformers/all-MiniLM-L6-v2`, and persists vectors in `ChromaDB`.
- **Three CrewAI Agents**: Content Analyst, Quiz Creator (`mcq`, `true_false`, `short_answer`), and Accuracy Reviewer.
- **True Standalone A2A Service**: FastAPI service on port `8001` exposing `/.well-known/agent-card.json` and `POST /a2a/v1` (JSON-RPC 2.0 `message/send`, `tasks/get`, `tasks/cancel`).
- **LangGraph Orchestration**: Stateful directed graph with conditional edges for missing evidence, revision loops (`MAX_REVISION_COUNT`), conflict escalation, human approval, n8n, and SMTP email delivery.
- **Teacher Approval Dashboard**: PIN-protected human approval gate recording status, comments, timestamp, and final approved payload in SQLite.
- **n8n Automation & Real Email Verification**: Exported n8n workflow (`workflows/study_material_automation.json`), SMTP delivery, and IMAP inbox receipt verification distinguishing `sent`, `delivered`, and `inbox_verified`.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Frontend Dashboard | Streamlit |
| Multi-Agent Collaboration | CrewAI (`Agent`, `Task`, `Crew`, `LLM`) |
| Workflow Orchestration | LangGraph (`StateGraph`, conditional routing) |
| Document Processing | PyMuPDF (`fitz`), `python-docx`, `langchain-text-splitters` |
| Embeddings & Vector DB | Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB |
| LLM Provider | Google Gemini API (configurable via `.env` for OpenAI/Ollama) |
| A2A Specialist Service | FastAPI + Uvicorn + HTTPX (JSON-RPC 2.0 A2A protocol) |
| Workflow Automation | n8n Webhook & HTTP Bridge (`api_server.py`) |
| Email Delivery & Verification | Python `smtplib` (SMTP/TLS) + `imaplib` (IMAP inbox check) |
| Persistence & Testing | SQLite (`database/db.py`), `pytest` |

---

## System Architecture

```mermaid
flowchart TB
    UI["Streamlit Dashboard (app.py :8501)"] --> LG["LangGraph Orchestrator (workflow/graph.py)"]
    N8N["n8n Workflow Engine (:5678)"] <--> API["FastAPI Automation Bridge (api_server.py :8000)"]
    API --> LG

    subgraph RAG["RAG Pipeline"]
        DL["Document Loader (PyMuPDF / DOCX / TXT)"] --> CH["Page-Preserving Chunker"]
        CH --> EMB["Sentence Transformers (all-MiniLM-L6-v2)"]
        EMB --> VDB["ChromaDB Vector Store"]
    end

    LG --> VDB
    LG --> CREW["CrewAI Multi-Agent Crew"]
    CREW --> CA["Agent 1: Content Analyst"]
    CREW --> QC["Agent 2: Quiz Creator"]
    CREW --> AR["Agent 3: Accuracy Reviewer"]

    LG -->|"HTTP JSON-RPC 2.0 (A2A)"| A2A["Standalone FastAPI A2A Service (:8001)"]
    LG --> HITL["Teacher Approval Gate (SQLite + PIN)"]
    HITL -->|"Only After Explicit Approval"| N8N
    HITL -->|"Only After Explicit Approval"| SMTP["SMTP Email Sender + IMAP Inbox Verifier"]
```

---

## Agent Responsibilities

1. **Content Analyst (`agents/content_analyst.py`)**:
   - Analyzes retrieved passages for the user's selected documents, subject, and topics.
   - Extracts core definitions, topics, subtopics, and takeaways.
   - Attaches verbatim `[Source: filename, Page: N]` citations and states explicitly when evidence is missing.
2. **Quiz Creator (`agents/quiz_creator.py`)**:
   - Generates `mcq`, `true_false`, and `short_answer` questions with answers, explanations, and citations.
   - Constrained strictly to retrieved passages and analyst notes.
3. **Accuracy Reviewer (`agents/accuracy_reviewer.py`)**:
   - Audits generated notes and every quiz question/answer against retrieved passages.
   - Flags unsupported claims, incorrect answers, or mismatched citations and returns structured revision instructions.
4. **A2A Specialist Agent (`a2a_service/specialist.py`)**:
   - Runs as a separate FastAPI microservice (`a2a_service/main.py`).
   - Validates citation existence against the retrieved chunk pool, checks lexical/claim grounding, detects passage-level contradictions, optionally runs an independent Gemini audit, and checks agreement with the CrewAI Accuracy Reviewer.

---

## RAG Architecture

1. **Upload & Validation**: Validates extension (`.pdf`, `.docx`, `.txt`) and size (`MAX_UPLOAD_SIZE_MB`).
2. **Page-Preserving Extraction**:
   - PDF: PyMuPDF extracts text page by page (`1`-indexed).
   - DOCX: Preserves explicit Word page breaks or logical ~450-word pages.
   - TXT: Splits on form feeds (`\f`) or ~2500-character logical pages.
3. **Chunking**: `RecursiveCharacterTextSplitter` splits each page independently so a chunk never spans across page numbers.
4. **Local Embedding**: `sentence-transformers/all-MiniLM-L6-v2` produces normalized dense vectors locally.
5. **Storage & Retrieval**: ChromaDB persists chunks and metadata (`doc_id`, `filename`, `page_number`, `citation`). Top-`k` passages are formatted with `[Source: filename, Page: N]` before passing to agents.

---

## LangGraph Workflow & Conflict Resolution

```mermaid
flowchart TD
    Start([Start]) --> DocProc[Document Processing]
    DocProc --> RAG[RAG Retrieval]
    RAG -->|No Evidence| Missing[Missing Evidence Handler]
    Missing --> HITL[Human Approval Gate]
    RAG -->|Passages Found| CA[Content Analyst]
    CA --> QC[Quiz Creator]
    QC --> AR[Accuracy Reviewer]
    AR --> A2A[A2A Specialist Verification]
    A2A --> CD[Conflict Detection]
    CD -->|"High Conflict & Revisions < Max"| Rev[Prepare Revision]
    Rev --> CA
    CD -->|"Unresolved / Max Revisions"| Esc[Escalate to Human]
    Esc --> HITL
    CD -->|"Clean Consensus"| HITL
    HITL -->|"Approved + PIN"| N8N[n8n Automation]
    HITL -->|"Revision Requested"| CA
    HITL -->|"Rejected"| End([Completion])
    N8N --> Email[SMTP Email Delivery]
    Email --> End
```

### Conflict Scenarios Handled
- Quiz Creator produces an unsupported question or invalid citation.
- Accuracy Reviewer rejects an incorrect answer or unsupported claim.
- A2A Specialist disagrees with the Accuracy Reviewer (`agrees_with_reviewer == False`).
- Two retrieved passages show opposing claims or conflicting numerical values (`passage_contradictions`).
- Unresolved conflicts or max-revision overflows are always escalated to the Teacher Approval Dashboard and never silently approved.

---

## A2A Specialist Service Protocol

The A2A Specialist runs independently via FastAPI (`a2a_service/main.py`) and implements the JSON-RPC 2.0 Agent2Agent specification:

- **Discovery (`GET /.well-known/agent-card.json` and `/.well-known/agent.json`)**:
  Returns the `A2AAgentCard` with supported interfaces, capabilities, and the `verify-study-content` skill.
- **Task Execution (`POST /a2a/v1`)**:
  Protected by `X-A2A-Token` header (`A2A_AUTH_TOKEN`). Accepts JSON-RPC 2.0 methods:
  - `message/send`: Accepts a `message` with `parts` (`text` + structured `data` containing notes, quiz, passages, and reviewer feedback), executes verification, stores task state, and returns an `A2ATask` with `artifacts`.
  - `tasks/get`: Retrieves stored task status and artifacts by task ID.
  - `tasks/cancel`: Cancels a tracked task.

---

## Human-in-the-Loop Approval

On **Page 6: Review and Approval**, the teacher inspects:
- Generated study notes, quiz questions, answers, and citations.
- Accuracy Reviewer feedback and A2A Specialist report.
- Highlighted conflicts and passage contradictions.

Decisions require the configured `TEACHER_APPROVAL_PIN` (`TEACHER_APPROVAL_PIN` in `.env`) to prevent unauthorized approvals. Every decision records `approval_status`, `teacher_comments`, `approved_by`, `approved_at`, and `final_output` in SQLite. **No email or n8n approval webhook is ever dispatched without explicit `approved` status.**

---

## n8n Workflow Automation

The exported workflow is located at [study_material_automation.json](file:///workflows/study_material_automation.json).

### Importing and Configuring in n8n
1. Start n8n (e.g., `npx n8n` or Docker `docker run -it --rm -p 5678:5678 n8nio/n8n`).
2. Open the n8n UI (`http://localhost:5678`) -> **Workflows** -> **Import from File** -> select `workflows/study_material_automation.json`.
3. Configure the **SMTP Account** credential inside the `Send Email - Approved Material` node with your Gmail/SMTP credentials.
4. Ensure `APP_API_URL` (default `http://127.0.0.1:8000`, or `http://host.docker.internal:8000` if n8n runs inside Docker) is reachable from n8n, and start `uvicorn api_server:app --port 8000`.
5. Activate the workflow in n8n and copy the Production Webhook URLs into `.env`:
   - `N8N_WEBHOOK_URL=http://localhost:5678/webhook/study-material-generate`
   - `N8N_APPROVAL_WEBHOOK_URL=http://localhost:5678/webhook/study-material-approve`

---

## Real Email Delivery & Inbox Verification

`automation/email_service.py` enforces `approval_status == "approved"` before connecting to SMTP (`smtplib.SMTP` / `SMTP_SSL`) and generates a unique `Message-ID` header.

### Delivery Status Lifecycle
- `sent`: Python SMTP client authenticated and the SMTP server accepted the message without refusing recipients.
- `delivered`: External relay / n8n workflow reported successful SMTP handoff.
- `inbox_verified`: `EmailService.verify_inbox_receipt()` logged into the destination test inbox via IMAP (`IMAP_HOST`:`IMAP_PORT`) and confirmed the message with the matching `Message-ID` (or subject) actually arrived in `INBOX`.
- `failed`: Missing credentials, refused recipient, or transport error.

### Verification Procedure
1. Configure `SMTP_*` and `IMAP_*` variables in `.env` (for Gmail, create an App Password).
2. Approve a generation in the **Review and Approval** page.
3. Click **Verify Receipt in Inbox (IMAP)** next to the email log entry to promote status from `sent` to `inbox_verified`.

---

## Project Structure

```text
study_material_quiz_generator/
├── app.py                              # Streamlit multi-page UI entrypoint
├── api_server.py                       # FastAPI REST bridge for n8n webhooks
├── config.py                           # Environment configuration & validation
├── requirements.txt                    # Pinned compatible Python dependencies
├── .env.example                        # Environment variable template
├── README.md
├── agents/
│   ├── __init__.py
│   ├── llm_factory.py                  # Gemini / OpenAI / Ollama CrewAI LLM factory
│   ├── content_analyst.py              # Agent 1: Content Analyst
│   ├── quiz_creator.py                 # Agent 2: Quiz Creator
│   ├── accuracy_reviewer.py            # Agent 3: Accuracy Reviewer
│   └── crew.py                         # CrewAI orchestration & JSON extraction
├── a2a_service/
│   ├── __init__.py
│   ├── protocol.py                     # A2A Agent Card & JSON-RPC 2.0 models
│   ├── specialist.py                   # Independent verification & contradiction engine
│   ├── main.py                         # FastAPI standalone A2A microservice (:8001)
│   └── client.py                       # HTTP JSON-RPC 2.0 A2A client
├── rag/
│   ├── __init__.py
│   ├── document_loader.py              # PyMuPDF, python-docx, TXT extractors
│   ├── chunker.py                      # Page-preserving RecursiveCharacterTextSplitter
│   ├── embeddings.py                   # Local Sentence Transformers embedder
│   ├── vector_store.py                 # ChromaDB persistent vector store
│   └── retriever.py                    # End-to-end RAG ingestion & retrieval
├── workflow/
│   ├── __init__.py
│   ├── state.py                        # Shared LangGraph WorkflowState
│   ├── nodes.py                        # LangGraph node implementations
│   └── graph.py                        # StateGraph wiring & WorkflowRunner
├── automation/
│   ├── __init__.py
│   ├── email_service.py                # Approval-gated SMTP sender & IMAP verifier
│   └── n8n_client.py                   # n8n webhook dispatcher
├── database/
│   ├── __init__.py
│   └── db.py                           # SQLite schema & CRUD persistence
├── ui/
│   ├── shared.py
│   ├── dashboard.py
│   ├── upload.py
│   ├── notes.py
│   ├── quiz.py
│   ├── agents.py
│   ├── approval.py
│   └── history.py
├── workflows/
│   └── study_material_automation.json  # Exported n8n workflow
├── sample_documents/                   # Sample PDF, DOCX, and TXT course files
├── scripts/
│   └── generate_samples.py             # Re-generates sample PDF & DOCX
└── tests/                              # Comprehensive pytest test suite
```

---

## Installation & Configuration

```bash
# 1. Create and activate virtual environment (Python 3.10+)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY, TEACHER_APPROVAL_PIN, SMTP/IMAP, and n8n URLs
```

---

## Running the Application

Start the services in separate terminals:

```bash
# Terminal 1: Standalone A2A Specialist Service (Mandatory)
uvicorn a2a_service.main:app --host 127.0.0.1 --port 8001

# Terminal 2: FastAPI Automation Bridge for n8n (Optional unless running n8n)
uvicorn api_server:app --host 127.0.0.1 --port 8000

# Terminal 3: Streamlit Frontend Dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Testing

Run the full automated test suite:

```bash
pytest -v
```

Tests cover:
- PDF/DOCX/TXT extraction and page preservation (`tests/test_rag.py`)
- Chunking, citation formatting, Sentence Transformers embedding, and ChromaDB retrieval (`tests/test_rag.py`)
- CrewAI agent collaboration and JSON output parsing (`tests/test_agents_and_workflow.py`)
- Real FastAPI A2A discovery + JSON-RPC `message/send` & `tasks/get` over HTTP (`tests/test_a2a_service.py`)
- Conflict detection, revision looping, max-revision escalation, and missing-evidence handling (`tests/test_agents_and_workflow.py`)
- Human approval PIN enforcement and SQLite persistence (`tests/test_approval_and_automation.py`)
- n8n webhook integration and SMTP/IMAP email delivery verification (`tests/test_approval_and_automation.py`)

---

## Evidence & Screenshots

Reference UI screenshots are stored in `docs/screenshots/`:

| Screenshot | Description |
| :--- | :--- |
| [01_dashboard.png](file:///docs/screenshots/01_dashboard.png) | System overview, uploaded document & generation metrics, live service readiness |
| [02_upload_rag.png](file:///docs/screenshots/02_upload_rag.png) | PDF upload (`machine_learning_fundamentals.pdf`), page extraction, and ChromaDB indexing |
| [03_notes_citations.png](file:///docs/screenshots/03_notes_citations.png) | Study notes generated by Content Analyst with `[Source: filename.pdf, Page: N]` citations |
| [04_quiz_citations.png](file:///docs/screenshots/04_quiz_citations.png) | Generated MCQ/True-False/Short-Answer quiz with expanded answer & citation |
| [05_crewai_agents.png](file:///docs/screenshots/05_crewai_agents.png) | All three CrewAI agents (Content Analyst, Quiz Creator, Accuracy Reviewer) outputs |
| [06_a2a_specialist.png](file:///docs/screenshots/06_a2a_specialist.png) | Standalone FastAPI A2A Specialist JSON-RPC 2.0 discovery & verification report |
| [07_langgraph_trace.png](file:///docs/screenshots/07_langgraph_trace.png) | LangGraph node-by-node execution trace |

> After configuring your own Gmail SMTP/IMAP credentials and approving a generation, capture your own approval & `inbox_verified` email screenshots under `docs/screenshots/`.

---

## Known Limitations & Setup Prerequisites

- **LLM API Key Required for Live Generation**: Live CrewAI generation requires a valid `GEMINI_API_KEY` (or `OPENAI_API_KEY` / local Ollama). Without it, RAG indexing, A2A deterministic verification, and unit tests still run, while live CrewAI execution raises a clear configuration error.
- **External n8n & Email Credentials**: Triggering live n8n workflows and sending real emails requires a running n8n instance and valid SMTP/IMAP credentials in `.env`.
- **Single-Host Local SQLite**: Designed for single-instructor local or demo deployment using SQLite WAL mode.
