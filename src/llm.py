"""Local Ollama LLM client for grounded RAG answer generation."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import httpx
from dotenv import load_dotenv

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "llama3.2:1b"


def build_rag_prompt(question: str, contexts: Sequence[dict[str, Any]]) -> str:
    """Construct a grounded prompt with document names and page numbers for citations."""
    context_blocks: list[str] = []
    for idx, ctx in enumerate(contexts, start=1):
        doc_name = ctx.get("document_name", "unknown")
        page_num = ctx.get("page_number", "?")
        text = ctx.get("text", "").strip()
        context_blocks.append(f"[Source {idx} | Document: {doc_name} | Page: {page_num}]\n{text}")

    joined_context = "\n\n".join(context_blocks)
    return (
        "You are an Intelligent PDF Knowledge Assistant. Answer the user's question using ONLY "
        "the provided document excerpts below. Do not invent facts outside the excerpts. "
        "If the excerpts do not contain the answer, clearly state that the uploaded documents "
        "do not contain enough information.\n"
        "Always cite the source document name and page number (e.g., `(document.pdf, Page 2)`) "
        "in your answer.\n\n"
        f"Context Excerpts:\n{joined_context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer:"
    )


class OllamaLLM:
    """Generates grounded answers from retrieved context using a local Ollama LLM."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)).rstrip("/")
        self.model = (model or os.getenv("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL)).strip() or DEFAULT_LLM_MODEL
        self.temperature = temperature
        self.timeout = timeout

    def generate_answer(self, question: str, contexts: Sequence[dict[str, Any]]) -> str:
        """Generate an answer grounded in retrieved PDF chunks via Ollama /api/generate."""
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question must not be empty.")
        if not contexts:
            return "No relevant document excerpts were found in the knowledge base to answer this question."

        prompt = build_rag_prompt(clean_question, contexts)
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            response = client.post(
                "/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
            )
            response.raise_for_status()
            answer = response.json().get("response", "").strip()
            if not answer:
                raise RuntimeError(f"Ollama model '{self.model}' returned an empty response.")
            return answer
