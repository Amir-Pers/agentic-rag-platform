from rag.retrieval.tokenizers.base import TokenizerProvider
from rag.retrieval.tokenizers.bge_m3 import BGEM3Tokenizer


_tokenizer_provider = BGEM3Tokenizer()


def get_tokenizer_provider() -> TokenizerProvider:
    """
    Return the configured tokenizer provider.

    The current implementation uses the local BGE-M3 tokenizer.
    """
    return _tokenizer_provider