from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.retrieval.tokenizers.service import get_tokenizer_provider


DEFAULT_CHUNK_SIZE = 320
DEFAULT_CHUNK_OVERLAP = 64

DEFAULT_CHUNK_UNIT = "tokens"

VALID_CHUNK_UNITS = {
    "characters",
    "tokens",
}


def _split_by_chars(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """
    Split documents into chunks based on character boundaries.

    Uses LangChain's RecursiveCharacterTextSplitter and
    preserves document metadata.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return splitter.split_documents(documents)


def _split_by_tokens(
    document: Document,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """
    Split a document into chunks based on BGE-M3 token boundaries.

    The original document text is preserved. Token offsets are used
    only to determine character boundaries for slicing the text.
    """

    text = document.page_content

    if not text.strip():
        return []

    tokenizer = get_tokenizer_provider()

    offsets = tokenizer.get_token_offsets(text)

    # Ignore special tokens such as CLS/EOS that have no character
    # span in the original text.
    text_offsets = [
        (start, end)
        for start, end in offsets
        if start != end
    ]

    if not text_offsets:
        return []

    chunks = []

    start_token = 0
    total_tokens = len(text_offsets)

    step = chunk_size - chunk_overlap

    while start_token < total_tokens:
        end_token = min(
            start_token + chunk_size,
            total_tokens,
        )

        start_char = text_offsets[start_token][0]
        end_char = text_offsets[end_token - 1][1]

        chunk_content = text[start_char:end_char]

        if chunk_content.strip():
            chunks.append(
                Document(
                    page_content=chunk_content,
                    metadata=document.metadata.copy(),
                )
            )

        # Once a chunk reaches the end of the document, stop.
        if end_token == total_tokens:
            break

        start_token += step

    return chunks


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    unit: str = DEFAULT_CHUNK_UNIT,
) -> list[Document]:
    """
    Split documents into smaller chunks while preserving metadata.

    Args:
        documents:
            Documents to split.

        chunk_size:
            Maximum chunk size.
            Interpreted as characters or tokens depending on ``unit``.

        chunk_overlap:
            Number of overlapping characters or tokens.

        unit:
            Chunking unit. Supported values:
            ``"characters"`` or ``"tokens"``.

    Returns:
        A list of chunked Documents.

    Raises:
        ValueError:
            If chunk_size or chunk_overlap is invalid,
            or if the chunking unit is unsupported.
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    if unit not in VALID_CHUNK_UNITS:
        raise ValueError(
            f"Unsupported chunking unit: {unit!r}. "
            f"Expected one of: {sorted(VALID_CHUNK_UNITS)}."
        )

    if unit == "characters":
        return _split_by_chars(
            documents=documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    chunks = []

    for document in documents:
        chunks.extend(
            _split_by_tokens(
                document=document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return chunks