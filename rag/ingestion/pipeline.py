"""
PDF ingestion pipeline.

This module coordinates document registration, PDF loading,
section extraction, chunking, embedding, and vector storage.
"""

from pathlib import Path
from rag.retrieval.bm25_manager import invalidate_bm25_index
from langchain_core.documents import Document

from rag.ingestion.chunking import split_documents
from rag.storage.document_store import get_or_create_document
from rag.retrieval.embeddings.service import get_embedding_provider
from rag.ingestion.pdf_loader import load_pdf
from rag.ingestion.section_extraction import extract_sections
from rag.storage.vector_store import store_chunk, get_chunks_by_document_id
from rag.core.config import EMBEDDING_PROVIDER, EMBEDDING_MODEL


def ingest_documents(documents: list[Document]) -> list[int]:
    """
    Extract sections, split documents into chunks, generate embeddings,
    and store the chunks in PostgreSQL.

    Args:
        documents: Page or section-level LangChain Documents.
            Each document must contain a valid ``document_id`` in
            its metadata.

    Returns:
        Database IDs of the stored chunks.

    Raises:
        ValueError: If documents are empty or a document is missing
            a valid document_id.
    """

    if not documents:
        raise ValueError("Documents cannot be empty.")

    for document in documents:
        document_id = document.metadata.get("document_id")

        if not isinstance(document_id, int) or document_id <= 0:
            raise ValueError(
                "Each document must contain a valid document_id."
            )

    sectioned_documents = extract_sections(documents)

    chunks = split_documents(sectioned_documents)

    stored_ids = []

    embedding_provider = get_embedding_provider(
        provider=EMBEDDING_PROVIDER,
        model=EMBEDDING_MODEL,
    )

    for chunk_index, chunk in enumerate(chunks):
        embedding = embedding_provider.embed_text(
            chunk.page_content
        )

        chunk_id = store_chunk(
            document=chunk,
            embedding=embedding,
            chunk_index=chunk_index,
        )

        stored_ids.append(chunk_id)

    if stored_ids:
        invalidate_bm25_index()

    return stored_ids


def ingest_pdf(file_path: str | Path) -> list[int]:
    """
    Register a PDF document and ingest its chunks if necessary.

    The document is registered using SHA-256 based deduplication.
    If the document already has stored chunks, the existing chunk
    IDs are returned and the PDF is not processed again.

    Workflow:

        PDF
         ↓
        get_or_create_document()
         ↓
        document_id
         ↓
        existing chunks?
         ├── YES → return existing chunk IDs
         │
         └── NO
              ↓
          load_pdf(file_path, document_id)
              ↓
          section extraction
              ↓
          chunking
              ↓
          chunk_index
              ↓
          embedding
              ↓
          rag_chunks

    Args:
        file_path: Path to the PDF file.

    Returns:
        Database IDs of the document chunks.
    """

    file_path = Path(file_path)

    document_id = get_or_create_document(
        file_path
    )

    existing_chunks = get_chunks_by_document_id(
        document_id
    )

    if existing_chunks:
        return [
            chunk["id"]
            for chunk in existing_chunks
        ]

    documents = load_pdf(file_path, document_id)

    return ingest_documents(documents)