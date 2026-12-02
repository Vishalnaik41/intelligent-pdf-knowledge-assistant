"""Live verification script for Ollama (embeddings + LLM) and Qdrant Cloud setup."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import OllamaEmbedder
from src.qdrant_client import Distance, ensure_collection, get_qdrant_client, test_connection


def check_ollama_connectivity(base_url: str) -> list[str]:
    """Verify Ollama server is reachable and return installed model names."""
    with httpx.Client(base_url=base_url, timeout=10.0) as client:
        resp = client.get("/api/tags")
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]


def check_llama_generation(base_url: str, model: str) -> str:
    """Verify the local LLM model can generate a response via Ollama."""
    with httpx.Client(base_url=base_url, timeout=60.0) as client:
        resp = client.post(
            "/api/generate",
            json={
                "model": model,
                "prompt": "Reply with exactly: OK",
                "stream": False,
            },
        )
        resp.raise_for_status()
        text = resp.json().get("response", "").strip()
        if not text:
            raise RuntimeError(f"Model '{model}' returned an empty response.")
        return text


def main() -> int:
    """Run all live verification checks and report PASS/FAIL per check."""
    load_dotenv()
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    llm_model = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:1b").strip() or "llama3.2:1b"
    all_passed = True

    # 1. Check Ollama connectivity
    try:
        models = check_ollama_connectivity(ollama_url)
        print(f"[PASS] 1. Ollama connectivity ({ollama_url}) — models: {models}")
    except Exception as exc:
        print(f"[FAIL] 1. Ollama connectivity: {exc}")
        all_passed = False

    # 2. Verify nomic-embed-text generates 768-dimensional embeddings
    embedder = OllamaEmbedder()
    try:
        doc_vectors = embedder.embed_documents(["Sample PDF chunk from page 1."])
        query_vector = embedder.embed_query("What is on page 1?")
        if len(doc_vectors[0]) != 768 or len(query_vector) != 768:
            raise ValueError(
                f"Expected 768 dims, got doc={len(doc_vectors[0])}, query={len(query_vector)}"
            )
        print(
            f"[PASS] 2. Embedding generation ({embedder.model}) — "
            f"doc_dim={len(doc_vectors[0])}, query_dim={len(query_vector)}"
        )
    except Exception as exc:
        print(f"[FAIL] 2. Embedding generation ({embedder.model}): {exc}")
        all_passed = False

    # 3. Verify llama3.2:1b can generate responses
    try:
        reply = check_llama_generation(ollama_url, llm_model)
        preview = reply.replace("\n", " ")[:80]
        print(f"[PASS] 3. LLM generation ({llm_model}) — response preview: {preview!r}")
    except Exception as exc:
        print(f"[FAIL] 3. LLM generation ({llm_model}): {exc}")
        all_passed = False

    # 4. Check Qdrant Cloud authentication using credentials from .env
    client = None
    try:
        client = get_qdrant_client()
        conn_status = test_connection(client)
        print(
            f"[PASS] 4. Qdrant Cloud authentication — existing collections: {conn_status['collections']}"
        )
    except Exception as exc:
        print(f"[FAIL] 4. Qdrant Cloud authentication: {exc}")
        all_passed = False

    # 5. Create pdf_knowledge_base collection (768, COSINE) if missing
    col_name = os.getenv("QDRANT_COLLECTION_NAME", "pdf_knowledge_base").strip() or "pdf_knowledge_base"
    if client is not None:
        try:
            col_status = ensure_collection(
                vector_size=768,
                collection_name=col_name,
                distance=Distance.COSINE,
                client=client,
            )
            action = "created" if col_status["created"] else "already exists"
            print(f"[PASS] 5. Collection setup ('{col_status['collection']}') — {action}")
        except Exception as exc:
            print(f"[FAIL] 5. Collection setup ('{col_name}'): {exc}")
            all_passed = False

        # 6. Verify the collection configuration
        try:
            info = client.get_collection(col_name)
            vectors_cfg = info.config.params.vectors
            actual_size = getattr(vectors_cfg, "size", None)
            actual_distance = getattr(vectors_cfg, "distance", None)
            if actual_size != 768 or actual_distance != Distance.COSINE:
                raise ValueError(
                    f"Expected size=768, distance=Cosine; got size={actual_size}, distance={actual_distance}"
                )
            print(
                f"[PASS] 6. Collection config verified — name='{col_name}', "
                f"size={actual_size}, distance={actual_distance}"
            )
        except Exception as exc:
            print(f"[FAIL] 6. Collection config verification ('{col_name}'): {exc}")
            all_passed = False
    else:
        print("[FAIL] 5. Collection setup — skipped because Qdrant Cloud authentication failed.")
        print("[FAIL] 6. Collection config verification — skipped because Qdrant Cloud authentication failed.")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
