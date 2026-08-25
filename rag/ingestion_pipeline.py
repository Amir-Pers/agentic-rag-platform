from pathlib import Path

from langchain_core.documents import Document

from rag.chunking import split_documents
from rag.embedding import embed_text
from rag.ingestion import load_pdf
from rag.section_extraction import extract_sections
from rag.vector_store import store_document


def ingest_documents(documents: list[Document]) -> list[int]:
    """
    Extract sections, chunk, embed, and store documents.

   Args:
        documents: LangChain documents returned by the ingestion layer.
        
    Returns:
        Database IDs of stored chunks.
    """

    if not documents:
        raise ValueError("Documents cannot be empty")

    sectioned_documents = extract_sections(documents)
    chunks = split_documents(sectioned_documents)

    stored_ids = []

    for chunk in chunks:
        embedding = embed_text(chunk.page_content)

        document_id = store_document(
            document=chunk,
            embedding=embedding,
        )

        stored_ids.append(document_id)

    return stored_ids


def ingest_pdf(file_path: str | Path) -> list[int]:
    """
    Load a PDF and ingest all of its chunks into the vector store.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Database IDs of stored chunks.
    """

    documents = load_pdf(file_path)

    return ingest_documents(documents)