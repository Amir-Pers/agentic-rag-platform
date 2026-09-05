from pathlib import Path

from tokenizers import Tokenizer

from rag.retrieval.tokenizers.base import TokenizerProvider


TOKENIZER_PATH = (
    Path(__file__).resolve().parents[1]
    / "tokenizer_assets"
    / "bge_m3_tokenizer.json"
)


class BGEM3Tokenizer(TokenizerProvider):
    """
    Tokenizer provider using the local BGE-M3 tokenizer.
    """

    def __init__(self) -> None:
        self._tokenizer = Tokenizer.from_file(
            str(TOKENIZER_PATH)
        )

    def tokenize(self, text: str) -> list[int]:
        if not text.strip():
            raise ValueError("Text cannot be empty.")

        encoding = self._tokenizer.encode(text)

        return encoding.ids

    def count_tokens(self, text: str) -> int:
        return len(
            self.tokenize(text)
        )

    def get_token_offsets(
        self,
        text: str,
    ) -> list[tuple[int, int]]:
        if not text.strip():
            raise ValueError("Text cannot be empty.")

        encoding = self._tokenizer.encode(text)

        return encoding.offsets