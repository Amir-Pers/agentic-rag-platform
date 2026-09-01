from pathlib import Path

from tokenizers import Tokenizer


TOKENIZER_PATH = (
    Path(__file__).resolve().parent
    / "tokenizer_assets"
    / "bge_m3_tokenizer.json"
)


_tokenizer = Tokenizer.from_file(
    str(TOKENIZER_PATH)
)


def tokenize_text(text: str) -> list[int]:
    """
    Tokenize text using the local BGE-M3 tokenizer.

    Returns:
        A list of tokenizer token IDs.

    Raises:
        ValueError:
            If text is empty or contains only whitespace.
    """

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    encoding = _tokenizer.encode(text)

    return encoding.ids


def count_tokens(text: str) -> int:
    """
    Return the number of BGE-M3 tokenizer tokens in text.
    """

    return len(
        tokenize_text(text)
    )


def get_token_offsets(text: str) -> list[tuple[int, int]]:
    """
    Return character offsets for each BGE-M3 token.

    Each tuple contains:

        (start_character, end_character)

    where the offsets refer to the original input text.

    Raises:
        ValueError:
            If text is empty or contains only whitespace.
    """

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    encoding = _tokenizer.encode(text)

    return encoding.offsets