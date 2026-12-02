"""Local Ollama embeddings client for generating document and query vectors."""

from __future__ import annotations

import os
from collections.abc import Sequence

import httpx
from dotenv import load_dotenv

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_EMBEDDING_DIMENSION = 768


class OllamaEmbedder:
    """Generates and validates fixed-dimension embeddings using the local Ollama API."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        expected_dimension: int | None = None,
        timeout: float = 60.0,
    ) -> None:
        load_dotenv()
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)).rstrip("/")
        self.model = (model or os.getenv("OLLAMA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)).strip()
        if expected_dimension is not None:
            self.expected_dimension = expected_dimension
        else:
            raw_dim = os.getenv("EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION)).strip()
            self.expected_dimension = int(raw_dim)

        if self.expected_dimension <= 0:
            raise ValueError(f"expected_dimension must be positive, got {self.expected_dimension}.")
        if not self.model:
            raise ValueError("OLLAMA_EMBEDDING_MODEL must not be empty.")

        self.timeout = timeout

    def _validate_vector(self, vector: Sequence[float], label: str = "embedding") -> list[float]:
        """Ensure every generated embedding matches the configured vector dimension."""
        result = [float(x) for x in vector]
        if len(result) != self.expected_dimension:
            raise ValueError(
                f"{label} dimension mismatch: expected {self.expected_dimension} "
                f"(model '{self.model}'), got {len(result)}."
            )
        return result

    def _request_embed(self, inputs: list[str]) -> list[list[float]]:
        """Call Ollama's /api/embed endpoint (with /api/embeddings fallback for older servers)."""
        if not inputs:
            return []

        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            response = client.post(
                "/api/embed",
                json={"model": self.model, "input": inputs},
            )
            if response.status_code == 404:
                # Fallback for legacy Ollama versions supporting only /api/embeddings
                vectors: list[list[float]] = []
                for text in inputs:
                    legacy_resp = client.post(
                        "/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    legacy_resp.raise_for_status()
                    data = legacy_resp.json()
                    vectors.append(self._validate_vector(data["embedding"], label="Ollama embedding"))
                return vectors

            response.raise_for_status()
            payload = response.json()
            raw_embeddings = payload.get("embeddings")
            if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(inputs):
                raise RuntimeError(
                    f"Unexpected response from Ollama /api/embed: expected {len(inputs)} embeddings."
                )
            return [self._validate_vector(vec, label="Ollama embedding") for vec in raw_embeddings]

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        """Generate validated embeddings for a sequence of document chunks."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        clean_texts = [t.strip() for t in texts]
        if any(not t for t in clean_texts):
            raise ValueError("Document chunk text must not be empty.")

        all_vectors: list[list[float]] = []
        for start in range(0, len(clean_texts), batch_size):
            batch = clean_texts[start : start + batch_size]
            all_vectors.extend(self._request_embed(batch))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate a validated embedding for a search query using the same model."""
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Query text must not be empty.")
        vectors = self._request_embed([clean_query])
        return self._validate_vector(vectors[0], label="Query embedding")
