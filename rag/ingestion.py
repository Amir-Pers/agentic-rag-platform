from pathlib import Path
import unicodedata

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def normalize_text(text: str) -> str:
    """
    Normalize Unicode characters and common Arabic characters
    used in Persian text.
    """
    text = unicodedata.normalize("NFKC", text)

    translation_table = str.maketrans({
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
    })

    return text.translate(translation_table)


def normalize_documents(documents: list[Document]) -> list[Document]:
    """
    Normalize the text content of all documents.
    """
    normalized_documents = []

    for document in documents:
        normalized_document = Document(
            page_content=normalize_text(document.page_content),
            metadata=document.metadata.copy(),
        )

        normalized_documents.append(normalized_document)

    return normalized_documents


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Load a PDF file and return its pages as standardized LangChain Documents.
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
            page_content=document.page_content,
            metadata={
                "source": file_path.name,
                "page": document.metadata["page"] + 1,
                "section": None,
            }
        )

        standardized_documents.append(standardized_document)

    return standardized_documents


def split_documents(documents):
    """
    Split loaded documents into smaller chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    return splitter.split_documents(documents)