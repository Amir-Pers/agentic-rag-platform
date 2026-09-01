"""
Integration tests for BM25 lexical retrieval.

Run with:

    python -m unittest rag.tests.phase12.test_bm25_retrieval -v
"""

import unittest

from langchain_core.documents import Document

from rag.storage.document_store import (
    create_document,
    get_document_by_sha256,
)
from rag.retrieval.bm25 import retrieve_bm25
from rag.storage.vector_store import (
    delete_chunk,
    store_chunk,
)


class BM25RetrievalTests(unittest.TestCase):
    """Integration tests for BM25 retrieval."""

    def setUp(self):
        self.document_sha256 = "b" * 64

        existing_document = get_document_by_sha256(
            self.document_sha256
        )

        if existing_document is not None:
            delete_chunk(
                existing_document["id"]
            )

        self.document_id = create_document(
            name="bm25_test.pdf",
            sha256=self.document_sha256,
            file_path="tests/bm25_test.pdf",
        )

    def tearDown(self):
        existing_document = get_document_by_sha256(
            self.document_sha256
        )

        if existing_document is not None:
            delete_chunk(
                existing_document["id"]
            )

    def test_retrieve_bm25_returns_keyword_relevant_chunk(self):
        """
        BM25 must rank the chunk containing the query keywords
        above unrelated chunks.
        """

        chunks = [
            Document(
                page_content=(
                    "شرایط لغو رزرو هتل عباسی: "
                    "لغو یک روز قبل از ورود شامل جریمه ۵۰ درصد است."
                ),
                metadata={
                    "document_id": self.document_id,
                    "source": "bm25_test.pdf",
                    "page": 1,
                    "section": "شرایط لغو رزرو",
                },
            ),
            Document(
                page_content=(
                    "رستوران هتل صبحانه و شام را برای مهمانان "
                    "ارائه می‌کند."
                ),
                metadata={
                    "document_id": self.document_id,
                    "source": "bm25_test.pdf",
                    "page": 2,
                    "section": "رستوران",
                },
            ),
        ]

        embedding = [0.1] * 1024

        for chunk_index, chunk in enumerate(chunks):
            store_chunk(
                document=chunk,
                embedding=embedding,
                chunk_index=chunk_index,
            )

        results = retrieve_bm25(
            "لغو رزرو هتل عباسی",
            top_k=5,
        )

        self.assertGreater(
            len(results),
            0,
        )

        first_result = results[0]

        self.assertEqual(
            first_result["document_id"],
            self.document_id,
        )

        self.assertEqual(
            first_result["chunk_index"],
            0,
        )

        self.assertEqual(
            first_result["source"],
            "bm25_test.pdf",
        )

        self.assertEqual(
            first_result["page"],
            1,
        )

        self.assertEqual(
            first_result["section"],
            "شرایط لغو رزرو",
        )

        self.assertGreater(
            first_result["score"],
            0,
        )

    def test_retrieve_bm25_respects_top_k(self):
        """
        BM25 must never return more than top_k results.
        """

        for chunk_index in range(3):
            chunk = Document(
                page_content=(
                    f"هتل رزرو اتاق خدمات شماره {chunk_index}"
                ),
                metadata={
                    "document_id": self.document_id,
                    "source": "bm25_test.pdf",
                    "page": chunk_index + 1,
                    "section": None,
                },
            )

            store_chunk(
                document=chunk,
                embedding=[0.1] * 1024,
                chunk_index=chunk_index,
            )

        results = retrieve_bm25(
            "هتل رزرو",
            top_k=2,
        )

        self.assertLessEqual(
            len(results),
            2,
        )

    def test_retrieve_bm25_rejects_empty_query(self):
        """An empty BM25 query must be rejected."""

        with self.assertRaises(ValueError):
            retrieve_bm25(
                "   ",
                top_k=5,
            )

    def test_retrieve_bm25_rejects_invalid_top_k(self):
        """A non-positive top_k must be rejected."""

        with self.assertRaises(ValueError):
            retrieve_bm25(
                "هتل",
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()