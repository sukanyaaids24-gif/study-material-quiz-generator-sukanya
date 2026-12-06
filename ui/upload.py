"""Page 2: Upload & Index Study Materials (PDF, DOCX, TXT)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config import get_settings
from database.db import DatabaseManager
from rag.document_loader import validate_upload_file
from rag.retriever import RAGRetriever


def render_upload_page(db: DatabaseManager) -> None:
    st.title("Upload Study Materials")
    st.write("Upload course PDFs, Word documents (`.docx`), or text files (`.txt`) for RAG indexing.")

    settings = get_settings()
    retriever = RAGRetriever(db=db)

    uploaded_files = st.file_uploader(
        f"Choose PDF, DOCX, or TXT files (max {settings.max_upload_size_mb} MB each)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index Uploaded Files", type="primary"):
        progress = st.progress(0)
        for idx, up_file in enumerate(uploaded_files):
            raw_bytes = up_file.getvalue()
            try:
                validate_upload_file(up_file.name, len(raw_bytes))
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up_file.name).suffix) as tmp:
                    tmp.write(raw_bytes)
                    tmp_path = Path(tmp.name)

                with st.spinner(f"Extracting, chunking & embedding '{up_file.name}'..."):
                    record = retriever.ingest_file(
                        tmp_path,
                        original_filename=up_file.name,
                        copy_to_uploads=True,
                    )
                tmp_path.unlink(missing_ok=True)
                st.success(
                    f"Indexed **{record['filename']}** — "
                    f"{record['page_count']} page(s), {record['chunk_count']} chunk(s)."
                )
            except Exception as exc:
                st.error(f"Failed to process '{up_file.name}': {exc}")
            progress.progress((idx + 1) / len(uploaded_files))

    st.divider()
    st.subheader("Indexed Documents")
    docs = db.list_documents()
    if not docs:
        st.info("No documents indexed yet.")
    else:
        table_rows = [
            {
                "ID": d["id"][:8],
                "Filename": d["filename"],
                "Type": d["file_type"].upper(),
                "Pages": d["page_count"],
                "Chunks": d["chunk_count"],
                "Size (KB)": round(d["file_size_bytes"] / 1024, 1),
                "Uploaded": d["uploaded_at"][:19].replace("T", " "),
            }
            for d in docs
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        col_del, col_btn = st.columns([3, 1])
        del_target = col_del.selectbox(
            "Manage Document",
            options=[d["id"] for d in docs],
            format_func=lambda did: next((x["filename"] for x in docs if x["id"] == did), did),
        )
        if col_btn.button("Delete Document", type="secondary"):
            if retriever.delete_document(del_target):
                st.success("Document removed from SQLite and ChromaDB.")
                st.rerun()

    st.divider()
    st.subheader("Test RAG Passage Retrieval")
    test_query = st.text_input("Search query (e.g., 'neural network backpropagation')", value="")
    if test_query.strip() and st.button("Retrieve Top Passages"):
        hits = retriever.retrieve(test_query.strip(), top_k=5)
        if not hits:
            st.warning("No matching passages found.")
        for i, h in enumerate(hits, start=1):
            with st.expander(f"#{i} {h.citation} — Similarity: {h.similarity:.3f}", expanded=(i == 1)):
                st.write(h.text)
