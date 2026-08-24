from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from rag.normalization import normalize_text


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Load a PDF file and return its pages as standardized, normalized
    LangChain Documents.

    Text is normalized (Unicode NFKC, Arabic->Persian mapping, and
    reversed-digit fix) right here at load time, so every Document
    returned by this function is already clean. Callers should NOT
    run normalize_documents() on the result again — fix_reversed_numbers()
    is not idempotent, so normalizing twice would re-reverse already
    correct digit sequences.
    """

    file_path = Path(file_path)

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    standardized_documents = []

    for document in documents:
        standardized_document = Document(
            page_content=normalize_text(document.page_content),
            metadata={
                "source": file_path.name,
                "page": document.metadata["page"] + 1,
                "section": None,
            }
        )

        standardized_documents.append(standardized_document)

    return standardized_documents