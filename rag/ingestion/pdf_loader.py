from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from rag.core.normalization import normalize_text


def load_pdf(file_path: str | Path, document_id: int) -> list[Document]:
    """
    Load a PDF file and return its pages as standardized,
    normalized LangChain Documents.

    Args:
        file_path: Path to the PDF file.
        document_id: Database ID of the registered document.

    Returns:
        A list of normalized page Documents.
    """

    file_path = Path(file_path)

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if document_id <= 0:
        raise ValueError("document_id must be greater than 0.")

    loader = PyPDFLoader(str(file_path))
    documents = loader.load()

    standardized_documents = []

    for document in documents:
        standardized_document = Document(
            page_content=normalize_text(document.page_content),
            metadata={
                "document_id": document_id,
                "source": file_path.name,
                "page": document.metadata["page"] + 1,
                "section": None,
            },
        )

        standardized_documents.append(standardized_document)

    return standardized_documents