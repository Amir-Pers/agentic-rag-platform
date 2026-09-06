"""
Document Deletion Tests.

These tests verify document deletion behavior in the vector storage
layer, including successful deletion and validation of document IDs.

Run with:

    python -m unittest rag.tests.phase14.test_delete_document -v
"""

import unittest
from unittest.mock import MagicMock, patch

from rag.storage.vector_store import delete_document


class DeleteDocumentTests(unittest.TestCase):
    """Test document deletion behavior."""

    @patch("rag.storage.vector_store.get_connection")
    def test_delete_document_executes_delete_query_and_commits(
        self,
        mock_get_connection,
    ):
        """Delete the document and commit the transaction."""
        mock_connection = MagicMock()
        mock_cursor = MagicMock()

        mock_get_connection.return_value.__enter__.return_value = (
            mock_connection
        )
        mock_connection.cursor.return_value.__enter__.return_value = (
            mock_cursor
        )

        delete_document(document_id=42)

        mock_cursor.execute.assert_called_once_with(
            """
                DELETE FROM documents
                WHERE id = %s;
                """,
            (42,),
        )

        mock_connection.commit.assert_called_once()

    @patch("rag.storage.vector_store.get_connection")
    def test_delete_document_rejects_invalid_document_id(
        self,
        mock_get_connection,
    ):
        """Reject a non-positive document ID before database access."""
        with self.assertRaises(ValueError) as context:
            delete_document(document_id=0)

        self.assertEqual(
            str(context.exception),
            "document_id must be greater than 0.",
        )

        mock_get_connection.assert_not_called()

    @patch("rag.storage.vector_store.get_connection")
    def test_delete_document_rejects_negative_document_id(
        self,
        mock_get_connection,
    ):
        """Reject a negative document ID before database access."""
        with self.assertRaises(ValueError) as context:
            delete_document(document_id=-1)

        self.assertEqual(
            str(context.exception),
            "document_id must be greater than 0.",
        )

        mock_get_connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()