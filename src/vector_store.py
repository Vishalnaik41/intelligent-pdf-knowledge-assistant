"""RAG vector store connecting PDF chunking, Ollama embeddings, and Qdrant Cloud."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

from src.embeddings import OllamaEmbedder
from src.pdf_processor import DocumentChunk, load_pdf_chunks, load_pdf_stream_chunks
from src.qdrant_client import (
    DEFAULT_COLLECTION_NAME,
    Distance,
    PointStruct,
    QdrantClient,
    ensure_collection,
    get_qdrant_client,
)


def _deterministic_point_id(chunk: DocumentChunk) -> str:
    """Create a stable UUID for a chunk so re-ingestion updates instead of duplicating."""
    digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
    key = f"{chunk.document_name}:p{chunk.page_number}:c{chunk.chunk_index}:{digest}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class PDFKnowledgeStore:
    """Manages ingestion and semantic retrieval for PDF chunks in Qdrant."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedder: OllamaEmbedder | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedder = embedder or OllamaEmbedder()
        self.client = client or get_qdrant_client()

    def ensure_ready(self) -> dict[str, Any]:
        """Ensure the Qdrant collection exists with matching dimension and cosine distance."""
        return ensure_collection(
            vector_size=self.embedder.expected_dimension,
            collection_name=self.collection_name,
            distance=Distance.COSINE,
            client=self.client,
        )

    def _assert_matching_dimension(self, vector: Sequence[float], label: str) -> None:
        """Ensure vector dimension matches the embedder and collection configuration."""
        if len(vector) != self.embedder.expected_dimension:
            raise ValueError(
                f"{label} dimension mismatch: expected {self.embedder.expected_dimension}, "
                f"got {len(vector)}."
            )

    def upsert_chunks(self, chunks: Sequence[DocumentChunk], batch_size: int = 32) -> int:
        """Embed document chunks via Ollama and upsert them with metadata into Qdrant."""
        if not chunks:
            return 0

        self.ensure_ready()
        texts = [chunk.text for chunk in chunks]
        vectors = self.embedder.embed_documents(texts, batch_size=batch_size)

        points: list[Any] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._assert_matching_dimension(vector, label="Document chunk embedding")
            points.append(
                PointStruct(
                    id=_deterministic_point_id(chunk),
                    vector=vector,
                    payload={
                        "text": chunk.text,
                        "document_name": chunk.document_name,
                        "page_number": chunk.page_number,
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )

        return len(points)

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> int:
        """Load a PDF, split pages into chunks, embed them, and upsert into Qdrant."""
        chunks = load_pdf_chunks(
            pdf_path=pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return self.upsert_chunks(chunks)

    def ingest_pdf_stream(
        self,
        stream: BinaryIO,
        document_name: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> int:
        """Load an in-memory PDF stream, chunk by page, embed, and upsert into Qdrant."""
        chunks = load_pdf_stream_chunks(
            stream=stream,
            document_name=document_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return self.upsert_chunks(chunks)

    def get_collection_point_count(self) -> int:
        """Return the number of vectors currently stored in the Qdrant collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)

    def query(self, query_text: str, limit: int = 5) -> list[dict[str, Any]]:
        """Embed a query using the same model and retrieve top matching chunks."""
        query_vector = self.embedder.embed_query(query_text)
        self._assert_matching_dimension(query_vector, label="Query embedding")

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "id": point.id,
                "score": point.score,
                "text": (point.payload or {}).get("text", ""),
                "document_name": (point.payload or {}).get("document_name", ""),
                "page_number": (point.payload or {}).get("page_number"),
            }
            for point in response.points
        ]
