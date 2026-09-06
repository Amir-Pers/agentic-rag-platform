from rag.retrieval.bm25 import BM25Index
from rag.storage.vector_store import get_all_chunks, get_chunks_version


class BM25IndexManager:

    def __init__(self) -> None:
        self._index: BM25Index | None = None
        self._version: tuple[int, int] | None = None

    def get_index(self) -> BM25Index:
        current_version = get_chunks_version()

        if self._index is None or current_version != self._version:
            documents = get_all_chunks()
            self._index = BM25Index(documents=documents)
            self._version = current_version

        return self._index

    def invalidate(self) -> None:
        self._index = None
        self._version = None


_bm25_index_manager = BM25IndexManager()


def get_bm25_index_manager() -> BM25IndexManager:
    return _bm25_index_manager


def invalidate_bm25_index() -> None:
    _bm25_index_manager.invalidate()