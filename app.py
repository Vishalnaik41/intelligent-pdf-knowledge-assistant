"""Streamlit UI for the Intelligent PDF Knowledge Assistant."""

from __future__ import annotations

import io
import os
from typing import Any

import httpx
import streamlit as st

from src.rag_pipeline import RAGAnswer, RAGPipeline

st.set_page_config(
    page_title="Intelligent PDF Knowledge Assistant",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    """Create and cache a RAGPipeline instance."""
    return RAGPipeline()


def _format_sources(sources: list[dict[str, Any]]) -> None:
    """Render document name and page-number references for retrieved chunks."""
    if not sources:
        st.info("No matching document excerpts were retrieved.")
        return

    with st.expander(f"Sources & Page References ({len(sources)} chunks retrieved)", expanded=True):
        for idx, src in enumerate(sources, start=1):
            doc_name = src.get("document_name") or "Unknown document"
            page_num = src.get("page_number")
            score = src.get("score")
            text = src.get("text", "")

            page_label = f"Page {page_num}" if page_num is not None else "Page ?"
            score_label = f" | Cosine similarity: {score:.4f}" if isinstance(score, (int, float)) else ""
            st.markdown(f"**{idx}. `{doc_name}` — {page_label}**{score_label}")
            st.caption(text)


def main() -> None:
    """Render the Streamlit Intelligent PDF Knowledge Assistant application."""
    st.title("Intelligent PDF Knowledge Assistant")
    st.caption(
        "Upload PDF documents, index page-aware chunks into Qdrant Cloud (`nomic-embed-text`, 768 dims), "
        "and ask grounded questions answered by `llama3.2:1b` via Ollama."
    )

    try:
        pipeline = get_pipeline()
    except Exception as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    with st.sidebar:
        st.header("Knowledge Base")

        try:
            vector_count = pipeline.store.get_collection_point_count()
            st.metric("Indexed Chunks in Qdrant", vector_count)
        except Exception as exc:
            st.warning(f"Could not read Qdrant collection count: {exc}")

        st.caption(
            f"Collection: `{pipeline.store.collection_name}`  \n"
            f"Embeddings: `{pipeline.store.embedder.model}` ({pipeline.store.embedder.expected_dimension}d, Cosine)  \n"
            f"LLM: `{pipeline.llm.model}`"
        )

        st.divider()
        st.subheader("Upload & Index PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        chunk_size = st.slider("Chunk size (characters)", min_value=300, max_value=2000, value=1000, step=100)
        chunk_overlap = st.slider("Chunk overlap (characters)", min_value=0, max_value=500, value=200, step=50)
        top_k = st.slider("Retrieved chunks per query", min_value=1, max_value=10, value=5)

        if chunk_overlap >= chunk_size:
            st.error("Chunk overlap must be smaller than chunk size.")

        if st.button("Index Uploaded PDFs", type="primary", disabled=not uploaded_files or chunk_overlap >= chunk_size):
            progress = st.progress(0, text="Starting PDF ingestion...")
            total_files = len(uploaded_files)
            total_chunks = 0

            for idx, uploaded_file in enumerate(uploaded_files, start=1):
                progress.progress(
                    int(((idx - 1) / total_files) * 100),
                    text=f"Processing {uploaded_file.name} ({idx}/{total_files})...",
                )
                try:
                    file_bytes = io.BytesIO(uploaded_file.getvalue())
                    count = pipeline.ingest_pdf_stream(
                        stream=file_bytes,
                        document_name=uploaded_file.name,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    if count == 0:
                        st.warning(f"`{uploaded_file.name}` contained no extractable text.")
                    else:
                        total_chunks += count
                        st.success(f"Indexed `{uploaded_file.name}` ({count} chunks).")
                except httpx.ConnectError:
                    st.error(
                        f"Could not connect to Ollama at `{os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}`. "
                        "Ensure `ollama serve` is running."
                    )
                    break
                except Exception as exc:
                    st.error(f"Failed to index `{uploaded_file.name}`: {exc}")

            progress.progress(100, text=f"Finished indexing {total_chunks} chunk(s).")
            if total_chunks > 0:
                st.rerun()

        if st.button("Clear Chat History"):
            st.session_state["messages"] = []
            st.rerun()

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _format_sources(msg["sources"])

    if question := st.chat_input("Ask a question about your uploaded PDFs..."):
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant chunks and generating answer..."):
                try:
                    result: RAGAnswer = pipeline.ask(question, top_k=top_k)
                    st.markdown(result.answer)
                    _format_sources(result.sources)
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": result.answer,
                            "sources": result.sources,
                        }
                    )
                except httpx.ConnectError:
                    err = (
                        "Unable to reach local Ollama server. Verify `ollama serve` is running and "
                        "`nomic-embed-text` / `llama3.2:1b` are available."
                    )
                    st.error(err)
                except Exception as exc:
                    st.error(f"Query failed: {exc}")


if __name__ == "__main__":
    main()
