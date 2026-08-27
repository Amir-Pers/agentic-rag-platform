"""
Integration tests for the PostgreSQL/pgvector vector store.

Run with:

    python -m unittest rag.tests.phase12.test_vector_store -v

These tests verify:

    - Storing a chunk with a valid document_id.
    - Storing and retrieving chunk metadata.
    - Persisting the embedding correctly.
    - Persisting chunk_index correctly.
    - Deleting a single chunk.
    - Deleting a parent document and its chunks through
      ON DELETE CASCADE.

Run with:

    python -m unittest rag.tests.phase12.test_vector_store -v
"""

import unittest

from langchain_core.documents import Document

from rag.document_store import (
    create_document,
    get_document_by_sha256,
)
from rag.vector_store import (
    get_chunks_by_document_id,
    store_document,
    get_chunk,
    delete_chunk,
    delete_document,
    get_all_chunks,
)


class VectorStoreTests(unittest.TestCase):
    """Integration tests for vector storage."""

    def setUp(self):
        """
        Create a parent document required by the rag_chunks foreign key.
        """

        self.document_sha256 = "a" * 64

        existing_document = get_document_by_sha256(
            self.document_sha256
        )

        if existing_document is not None:
            delete_document(
                existing_document["id"]
            )

        self.document_id = create_document(
            name="test.pdf",
            sha256=self.document_sha256,
            file_path="tests/test.pdf",
        )

    def tearDown(self):
        """
        Remove the test document if it still exists.

        The cascade test deletes the document explicitly, so in that
        case there is nothing left for tearDown to remove.
        """

        if self.document_id is None:
            return

        existing_document = get_document_by_sha256(
            self.document_sha256
        )

        if existing_document is not None:
            delete_document(
                existing_document["id"]
            )

    def test_store_get_and_delete_chunk(self):
        """
        A chunk must be stored, retrieved, and deleted correctly.
        """

        document = Document(
            page_content="این یک chunk آزمایشی برای vector store است.",
            metadata={
                "document_id": self.document_id,
                "source": "test.pdf",
                "page": 1,
                "section": None,
            },
        )

        embedding = [0.1] * 1024
        chunk_index = 0

        # Store
        chunk_id = store_document(
            document=document,
            embedding=embedding,
            chunk_index=chunk_index,
        )

        self.assertIsInstance(
            chunk_id,
            int,
        )

        self.assertGreater(
            chunk_id,
            0,
        )

        try:
            # Get
            row = get_chunk(
                chunk_id
            )

            self.assertIsNotNone(
                row
            )

            self.assertEqual(
                row[0],
                chunk_id,
            )

            self.assertEqual(
                row[1],
                self.document_id,
            )

            self.assertEqual(
                row[2],
                chunk_index,
            )

            self.assertEqual(
                row[3],
                document.page_content,
            )

            self.assertEqual(
                row[4],
                "test.pdf",
            )

            self.assertEqual(
                row[5],
                1,
            )

            self.assertIsNone(
                row[6]
            )

            embedding_from_db = row[7].to_list()

            self.assertEqual(
                len(embedding_from_db),
                1024,
            )

            self.assertAlmostEqual(
                embedding_from_db[0],
                0.1,
            )

            self.assertAlmostEqual(
                embedding_from_db[-1],
                0.1,
            )

        finally:
            delete_chunk(
                chunk_id
            )

        # Verify deletion
        row = get_chunk(
            chunk_id
        )

        self.assertIsNone(
            row
        )

    def test_delete_document_cascades_to_chunks(self):
        """
        Deleting a parent document must automatically delete
        all associated chunks through ON DELETE CASCADE.
        """

        document = Document(
            page_content="این chunk برای تست cascade است.",
            metadata={
                "document_id": self.document_id,
                "source": "test.pdf",
                "page": 1,
                "section": "تست",
            },
        )

        embedding = [0.2] * 1024

        chunk_id = store_document(
            document=document,
            embedding=embedding,
            chunk_index=0,
        )

        self.assertIsNotNone(
            get_chunk(chunk_id)
        )

        # Delete parent document.
        delete_document(
            self.document_id
        )

        # Verify that the chunk was automatically deleted.
        self.assertIsNone(
            get_chunk(chunk_id)
        )

        # The document was already deleted.
        self.document_id = None


    def test_get_chunks_by_document_id_returns_chunks_in_order(self):
        """
        Stored chunks must be retrievable by document ID
        and returned in ascending chunk_index order.
        """

        document = Document(
            page_content="اولین chunk آزمایشی.",
            metadata={
                "document_id": self.document_id,
                "source": "test.pdf",
                "page": 1,
                "section": None,
            },
        )

        embedding = [0.1] * 1024

        first_chunk_id = store_document(
            document=document,
            embedding=embedding,
            chunk_index=0,
        )

        second_document = Document(
            page_content="دومین chunk آزمایشی.",
            metadata={
                "document_id": self.document_id,
                "source": "test.pdf",
                "page": 2,
                "section": "قوانین",
            },
        )

        second_chunk_id = store_document(
            document=second_document,
            embedding=embedding,
            chunk_index=1,
        )

        try:
            chunks = get_chunks_by_document_id(
                self.document_id
            )

            self.assertEqual(
                len(chunks),
                2,
            )

            self.assertEqual(
                chunks[0]["id"],
                first_chunk_id,
            )

            self.assertEqual(
                chunks[0]["document_id"],
                self.document_id,
            )

            self.assertEqual(
                chunks[0]["chunk_index"],
                0,
            )

            self.assertEqual(
                chunks[0]["content"],
                document.page_content,
            )

            self.assertEqual(
                chunks[0]["page"],
                1,
            )

            self.assertIsNone(
                chunks[0]["section"]
            )

            self.assertEqual(
                chunks[1]["id"],
                second_chunk_id,
            )

            self.assertEqual(
                chunks[1]["document_id"],
                self.document_id,
            )

            self.assertEqual(
                chunks[1]["chunk_index"],
                1,
            )

            self.assertEqual(
                chunks[1]["content"],
                second_document.page_content,
            )

            self.assertEqual(
                chunks[1]["page"],
                2,
            )

            self.assertEqual(
                chunks[1]["section"],
                "قوانین",
            )

        finally:
            delete_document(
                self.document_id
            )

            
    def test_get_all_chunks_returns_complete_metadata(self):
        """
        get_all_chunks must return stored chunks with complete
        metadata required by lexical retrieval.
        """

        first_document = Document(
            page_content="اولین chunk برای تست BM25.",
            metadata={
                "document_id": self.document_id,
                "source": "test.pdf",
                "page": 1,
                "section": "رزرو",
            },
        )

        second_document = Document(
            page_content="دومین chunk برای تست BM25.",
            metadata={
                "document_id": self.document_id,
                "source": "test.pdf",
                "page": 2,
                "section": None,
            },
        )

        embedding = [0.1] * 1024

        first_chunk_id = store_document(
            document=first_document,
            embedding=embedding,
            chunk_index=0,
        )

        second_chunk_id = store_document(
            document=second_document,
            embedding=embedding,
            chunk_index=1,
        )

        try:
            chunks = get_all_chunks()

            matching_chunks = [
                chunk
                for chunk in chunks
                if chunk["document_id"] == self.document_id
            ]

            self.assertEqual(
                len(matching_chunks),
                2,
            )

            self.assertEqual(
                matching_chunks[0]["id"],
                first_chunk_id,
            )

            self.assertEqual(
                matching_chunks[0]["chunk_index"],
                0,
            )

            self.assertEqual(
                matching_chunks[0]["content"],
                first_document.page_content,
            )

            self.assertEqual(
                matching_chunks[0]["source"],
                "test.pdf",
            )

            self.assertEqual(
                matching_chunks[0]["page"],
                1,
            )

            self.assertEqual(
                matching_chunks[0]["section"],
                "رزرو",
            )

            self.assertEqual(
                matching_chunks[1]["id"],
                second_chunk_id,
            )

            self.assertEqual(
                matching_chunks[1]["chunk_index"],
                1,
            )

            self.assertIsNone(
                matching_chunks[1]["section"]
            )

        finally:
            delete_document(
                self.document_id
            )


if __name__ == "__main__":
    unittest.main()