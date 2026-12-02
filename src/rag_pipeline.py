"""End-to-end RAG pipeline orchestrating PDF ingestion, Qdrant retrieval, and Ollama QA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from src.llm import OllamaLLM
from src.vector_store import PDFKnowledgeStore


@dataclass(frozen=True)
class RAGAnswer:
    """Structured answer with source citations from retrieved PDF chunks."""

    question: str
    answer: str
    sources: list[dict[str, Any]]


class RAGPipeline:
    """Coordinates document ingestion and grounded question answering."""

    def __init__(
        self,
        store: PDFKnowledgeStore | None = None,
        llm: OllamaLLM | None = None,
    ) -> None:
        self.store = store or PDFKnowledgeStore()
        self.llm = llm or OllamaLLM()

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> int:
        """Ingest a PDF file from disk into Qdrant."""
        return self.store.ingest_pdf(
            pdf_path=pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def ingest_pdf_stream(
        self,
        stream: BinaryIO,
        document_name: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> int:
        """Ingest an uploaded PDF stream into Qdrant."""
        return self.store.ingest_pdf_stream(
            stream=stream,
            document_name=document_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def ask(self, question: str, top_k: int = 5) -> RAGAnswer:
        """Retrieve relevant chunks via cosine similarity and generate a grounded answer."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        retrieved = self.store.query(question, limit=top_k)
        answer = self.llm.generate_answer(question=question, contexts=retrieved)
        return RAGAnswer(
            question=question.strip(),
            answer=answer,
            sources=retrieved,
        )
