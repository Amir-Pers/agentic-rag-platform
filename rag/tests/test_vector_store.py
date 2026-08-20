"""
Run with:

    python -m unittest rag.tests.test_vector_store -v
"""
import unittest

from langchain_core.documents import Document

from rag.vector_store import (
    store_document,
    get_document,
    delete_document,
)


class VectorStoreTests(unittest.TestCase):

    def test_store_get_and_delete_document(self):
        document = Document(
            page_content="این یک chunk آزمایشی برای vector store است.",
            metadata={
                "source": "test.pdf",
                "page": 1,
                "section": None,
            },
        )

        embedding = [0.1] * 1024

        # Store
        document_id = store_document(
            document,
            embedding,
        )

        self.assertIsInstance(document_id, int)
        self.assertGreater(document_id, 0)

        try:
            # Get
            row = get_document(document_id)

            self.assertIsNotNone(row)

            self.assertEqual(row[0], document_id)
            self.assertEqual(
                row[1],
                document.page_content,
            )
            self.assertEqual(
                row[2],
                "test.pdf",
            )
            self.assertEqual(
                row[3],
                1,
            )
            self.assertIsNone(row[4])

            embedding_from_db = row[5].to_list()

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
            # Delete
            delete_document(document_id)

        # Verify deletion
        row = get_document(document_id)

        self.assertIsNone(row)


if __name__ == "__main__":
    unittest.main()