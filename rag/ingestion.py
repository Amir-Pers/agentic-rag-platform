import re
import unicodedata
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
LATIN_DIGITS = "0123456789"
DIGIT_CHARS = f"{PERSIAN_DIGITS}{ARABIC_DIGITS}{LATIN_DIGITS}"


_NUMBER_PATTERN = re.compile(
    rf"(?P<time>[{DIGIT_CHARS}]+:[{DIGIT_CHARS}]+)"
    rf"|(?P<percent>[{DIGIT_CHARS}]+)(?=[٪%])"
    rf"|(?P<plain>[{DIGIT_CHARS}]+)"
)


def _reverse_matched_number(match: re.Match) -> str:
    group_name = match.lastgroup
    return match.group(group_name)[::-1]


def fix_reversed_numbers(text: str) -> str:
    """
    Fix digit sequences whose character order was reversed during
    PDF text extraction due to RTL/LTR bidi handling
    (e.g. "00:41" -> "14:00", "42" -> "24", "05%" -> "50%").
    """
    return _NUMBER_PATTERN.sub(_reverse_matched_number, text)


def normalize_text(text: str) -> str:
    """
    Normalize Unicode characters and common Arabic characters
    used in Persian text, and fix reversed digit sequences
    caused by PDF extraction.
    """
    text = unicodedata.normalize("NFKC", text)

    translation_table = str.maketrans({
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
    })

    text = text.translate(translation_table)
    text = fix_reversed_numbers(text)

    return text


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
