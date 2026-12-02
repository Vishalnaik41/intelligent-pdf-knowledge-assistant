"""PDF text extraction and chunking with page-level metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a text chunk extracted from a PDF page."""

    text: str
    document_name: str
    page_number: int
    chunk_index: int


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split text into overlapping character chunks preferring whitespace boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    text_len = len(normalized)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_pos = normalized.rfind(" ", start, end)
            if split_pos > start + chunk_size // 2:
                end = split_pos

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _extract_reader_chunks(
    reader: PdfReader,
    document_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Extract overlapping text chunks with 1-based page numbers from a PdfReader."""
    results: list[DocumentChunk] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        page_chunks = split_text_into_chunks(
            raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_idx, chunk_text in enumerate(page_chunks):
            results.append(
                DocumentChunk(
                    text=chunk_text,
                    document_name=document_name,
                    page_number=page_idx,
                    chunk_index=chunk_idx,
                )
            )

    return results


def load_pdf_stream_chunks(
    stream: BinaryIO,
    document_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Extract text chunks from an in-memory PDF stream (e.g., Streamlit UploadedFile)."""
    reader = PdfReader(stream)
    return _extract_reader_chunks(
        reader=reader,
        document_name=document_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def load_pdf_chunks(
    pdf_path: str | Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Extract text from each page of a PDF and return DocumentChunk items."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    reader = PdfReader(str(path))
    return _extract_reader_chunks(
        reader=reader,
        document_name=path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
