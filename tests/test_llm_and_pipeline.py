"""Offline unit tests for OllamaLLM and RAGPipeline."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from src.llm import OllamaLLM, build_rag_prompt
from src.rag_pipeline import RAGPipeline


class FakeGenerateResponse:
    """Minimal mock for httpx.Response from /api/generate."""

    def __init__(self, status_code: int, json_data: dict) -> None:
        self.status_code = status_code
        self._json_data = json_data

    def json(self) -> dict:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestLLMAndPipeline(unittest.TestCase):
    """Validates prompt construction, grounded LLM calls, and RAGPipeline orchestration."""

    def test_build_rag_prompt_includes_document_and_page(self) -> None:
        prompt = build_rag_prompt(
            "What is the project codename?",
            [{"document_name": "spec.pdf", "page_number": 2, "text": "Codename is Aurora."}],
        )
        self.assertIn("spec.pdf", prompt)
        self.assertIn("Page: 2", prompt)
        self.assertIn("Codename is Aurora.", prompt)

    def test_ollama_llm_generate_answer(self) -> None:
        mock_http = MagicMock()
        mock_http.__enter__.return_value = mock_http
        mock_http.post.return_value = FakeGenerateResponse(
            200,
            {"response": "The codename is Aurora (spec.pdf, Page 2)."},
        )

        with patch("src.llm.httpx.Client", return_value=mock_http):
            llm = OllamaLLM(base_url="http://localhost:11434", model="llama3.2:1b")
            answer = llm.generate_answer(
                "What is the project codename?",
                [{"document_name": "spec.pdf", "page_number": 2, "text": "Codename is Aurora."}],
            )

        self.assertIn("Aurora", answer)

    def test_rag_pipeline_ask_returns_answer_and_sources(self) -> None:
        mock_store = MagicMock()
        mock_store.query.return_value = [
            {
                "id": "p1",
                "score": 0.91,
                "text": "The retention period is 90 days.",
                "document_name": "policy.pdf",
                "page_number": 4,
            }
        ]
        mock_llm = MagicMock()
        mock_llm.generate_answer.return_value = "The retention period is 90 days (policy.pdf, Page 4)."

        pipeline = RAGPipeline(store=mock_store, llm=mock_llm)
        result = pipeline.ask("How long is data retained?", top_k=3)

        mock_store.query.assert_called_once_with("How long is data retained?", limit=3)
        self.assertEqual(result.sources[0]["document_name"], "policy.pdf")
        self.assertEqual(result.sources[0]["page_number"], 4)
        self.assertIn("90 days", result.answer)


if __name__ == "__main__":
    unittest.main()
