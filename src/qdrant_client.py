"""Qdrant Cloud connectivity and collection management module."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def _import_qdrant_sdk() -> tuple[Any, Any, Any, Any]:
    """Import Qdrant SDK symbols without module-name shadowing."""
    module_dir = str(Path(__file__).resolve().parent)
    original_path = list(sys.path)
    try:
        sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != module_dir]
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        return QdrantClient, Distance, PointStruct, VectorParams
    finally:
        sys.path = original_path


QdrantClient, Distance, PointStruct, VectorParams = _import_qdrant_sdk()

DEFAULT_COLLECTION_NAME = "pdf_knowledge_base"
DEFAULT_VECTOR_SIZE = 768


def _load_config() -> tuple[str, str, str, int]:
    """Load Qdrant Cloud configuration from .env and environment variables."""
    load_dotenv()

    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()
    collection_name = os.getenv("QDRANT_COLLECTION_NAME", DEFAULT_COLLECTION_NAME).strip() or DEFAULT_COLLECTION_NAME
    vector_size = int(os.getenv("EMBEDDING_DIMENSION", str(DEFAULT_VECTOR_SIZE)).strip())

    if not url:
        raise ValueError("QDRANT_URL is not set. Add it to your local .env file.")
    if not api_key:
        raise ValueError("QDRANT_API_KEY is not set. Enter your Qdrant API key directly in your local .env file.")
    if vector_size <= 0:
        raise ValueError(f"EMBEDDING_DIMENSION must be positive, got {vector_size}.")

    return url, api_key, collection_name, vector_size


def get_qdrant_client() -> QdrantClient:
    """Create and return an authenticated Qdrant Cloud client."""
    url, api_key, _, _ = _load_config()
    return QdrantClient(url=url, api_key=api_key)


def test_connection(client: QdrantClient | None = None) -> dict[str, Any]:
    """Verify Qdrant Cloud connectivity and return cluster collection metadata."""
    qdrant = client or get_qdrant_client()
    response = qdrant.get_collections()
    collections = [c.name for c in response.collections]
    return {
        "connected": True,
        "collections": collections,
    }


def ensure_collection(
    vector_size: int | None = None,
    collection_name: str | None = None,
    distance: Distance = Distance.COSINE,
    client: QdrantClient | None = None,
) -> dict[str, Any]:
    """Create the collection if it does not already exist, avoiding duplicates.

    Args:
        vector_size: Actual output dimension of the embedding model (defaults to EMBEDDING_DIMENSION / 768).
        collection_name: Target collection name. Defaults to QDRANT_COLLECTION_NAME or 'pdf_knowledge_base'.
        distance: Similarity metric (defaults to Cosine distance).
        client: Optional pre-initialized QdrantClient instance.

    Returns:
        A summary dict indicating whether the collection was created or already existed.
    """
    _, _, env_collection, env_vector_size = _load_config()
    target_size = env_vector_size if vector_size is None else vector_size
    if target_size <= 0:
        raise ValueError(f"vector_size must be a positive integer, got {target_size}.")

    target_name = collection_name or env_collection
    qdrant = client or get_qdrant_client()

    if qdrant.collection_exists(target_name):
        info = qdrant.get_collection(target_name)
        existing_vectors = info.config.params.vectors
        existing_size = getattr(existing_vectors, "size", None)
        existing_distance = getattr(existing_vectors, "distance", None)
        if existing_size is not None and existing_size != target_size:
            raise ValueError(
                f"Collection '{target_name}' already exists with vector size {existing_size}, "
                f"which does not match requested vector size {target_size}."
            )
        return {
            "collection": target_name,
            "created": False,
            "vector_size": existing_size,
            "distance": str(existing_distance) if existing_distance is not None else None,
        }

    qdrant.create_collection(
        collection_name=target_name,
        vectors_config=VectorParams(size=target_size, distance=distance),
    )
    return {
        "collection": target_name,
        "created": True,
        "vector_size": target_size,
        "distance": str(distance),
    }


def main() -> int:
    """Run connection test and ensure the target collection exists."""
    parser = argparse.ArgumentParser(description="Test Qdrant Cloud connectivity and manage collections.")
    parser.add_argument(
        "--vector-size",
        type=int,
        default=None,
        help="Embedding model vector dimension (defaults to EMBEDDING_DIMENSION or 768).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Collection name override (defaults to QDRANT_COLLECTION_NAME or 'pdf_knowledge_base').",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only test Qdrant connectivity without creating the collection.",
    )
    args = parser.parse_args()

    try:
        client = get_qdrant_client()
        status = test_connection(client)
        print(f"Connection succeeded. Existing collections: {status['collections']}")

        if not args.check_only:
            result = ensure_collection(
                vector_size=args.vector_size,
                collection_name=args.collection,
                distance=Distance.COSINE,
                client=client,
            )
            action = "Created" if result["created"] else "Already exists"
            print(
                f"{action}: collection='{result['collection']}', "
                f"vector_size={result['vector_size']}, distance={result['distance']}"
            )
        return 0
    except Exception as exc:
        print(f"Qdrant operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
