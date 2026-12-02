"""Offline unit tests for PDF chunking, Ollama embeddings, and Qdrant vector store."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.embeddings import OllamaEmbedder
from src.pdf_processor import DocumentChunk, split_text_into_chunks
from src.qdrant_client import Distance, ensure_collection
from src.vector_store import PDFKnowledgeStore


class FakeResponse:
    """Minimal mock for httpx.Response."""

    def __init__(self, status_code: int, json_data: dict) -> None:
        self.status_code = status_code
        self._json_data = json_data

    def json(self) -> dict:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class TestRAGPipeline(unittest.TestCase):
    """Validates configuration, embedding dimensions, payloads, and collection setup."""

    def test_ollama_embedder_document_and_query_dimensions_match(self) -> None:
        fake_vec = [0.01] * 768
        mock_http = MagicMock()
        mock_http.__enter__.return_value = mock_http
        mock_http.post.return_value = FakeResponse(200, {"embeddings": [fake_vec]})

        with patch("src.embeddings.httpx.Client", return_value=mock_http):
            embedder = OllamaEmbedder(
                base_url="http://localhost:11434",
                model="nomic-embed-text",
                expected_dimension=768,
            )
            doc_vecs = embedder.embed_documents(["Document chunk text"])
            query_vec = embedder.embed_query("Search query")

        self.assertEqual(len(doc_vecs), 1)
        self.assertEqual(len(doc_vecs[0]), 768)
        self.assertEqual(len(query_vec), 768)

    def test_ollama_embedder_rejects_wrong_dimension(self) -> None:
        wrong_vec = [0.01] * 384
        mock_http = MagicMock()
        mock_http.__enter__.return_value = mock_http
        mock_http.post.return_value = FakeResponse(200, {"embeddings": [wrong_vec]})

        with patch("src.embeddings.httpx.Client", return_value=mock_http):
            embedder = OllamaEmbedder(
                base_url="http://localhost:11434",
                model="nomic-embed-text",
                expected_dimension=768,
            )
            with self.assertRaises(ValueError):
                embedder.embed_query("Mismatch test")

    def test_ensure_collection_creates_and_avoids_duplicates(self) -> None:
        mock_client = MagicMock()
        mock_client.collection_exists.return_value = False

        with patch.dict(
            "os.environ",
            {
                "QDRANT_URL": "https://example.cloud.qdrant.io",
                "QDRANT_API_KEY": "dummy-test-value",
                "QDRANT_COLLECTION_NAME": "pdf_knowledge_base",
                "EMBEDDING_DIMENSION": "768",
            },
        ):
            created = ensure_collection(vector_size=768, distance=Distance.COSINE, client=mock_client)
            self.assertTrue(created["created"])
            self.assertEqual(created["collection"], "pdf_knowledge_base")
            self.assertEqual(created["vector_size"], 768)
            mock_client.create_collection.assert_called_once()

            mock_client.collection_exists.return_value = True
            mock_client.get_collection.return_value = SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=SimpleNamespace(size=768, distance=Distance.COSINE)
                    )
                )
            )
            reused = ensure_collection(vector_size=768, distance=Distance.COSINE, client=mock_client)
            self.assertFalse(reused["created"])
            self.assertEqual(mock_client.create_collection.call_count, 1)

    def test_vector_store_upserts_required_payload_and_queries(self) -> None:
        fake_vec = [0.02] * 768
        mock_embedder = MagicMock(spec=OllamaEmbedder)
        mock_embedder.expected_dimension = 768
        mock_embedder.embed_documents.return_value = [fake_vec]
        mock_embedder.embed_query.return_value = fake_vec

        mock_client = MagicMock()
        mock_client.collection_exists.return_value = True
        mock_client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=SimpleNamespace(size=768, distance=Distance.COSINE)
                )
            )
        )
        mock_client.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="point-1",
                    score=0.95,
                    payload={
                        "text": "Sample PDF text",
                        "document_name": "guide.pdf",
                        "page_number": 3,
                    },
                )
            ]
        )

        with patch.dict(
            "os.environ",
            {
                "QDRANT_URL": "https://example.cloud.qdrant.io",
                "QDRANT_API_KEY": "dummy-test-value",
                "QDRANT_COLLECTION_NAME": "pdf_knowledge_base",
                "EMBEDDING_DIMENSION": "768",
            },
        ):
            store = PDFKnowledgeStore(
                collection_name="pdf_knowledge_base",
                embedder=mock_embedder,
                client=mock_client,
            )
            chunks = [
                DocumentChunk(
                    text="Sample PDF text",
                    document_name="guide.pdf",
                    page_number=3,
                    chunk_index=0,
                )
            ]
            count = store.upsert_chunks(chunks)
            self.assertEqual(count, 1)

            upserted_points = mock_client.upsert.call_args.kwargs["points"]
            self.assertEqual(
                upserted_points[0].payload,
                {
                    "text": "Sample PDF text",
                    "document_name": "guide.pdf",
                    "page_number": 3,
                },
            )

            hits = store.query("Sample query", limit=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["document_name"], "guide.pdf")
            self.assertEqual(hits[0]["page_number"], 3)
            self.assertEqual(hits[0]["text"], "Sample PDF text")

    def test_split_text_into_chunks_preserves_content(self) -> None:
        text = " ".join(f"word{i}" for i in range(150))
        chunks = split_text_into_chunks(text, chunk_size=200, chunk_overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 200 for c in chunks))


if __name__ == "__main__":
    unittest.main()
