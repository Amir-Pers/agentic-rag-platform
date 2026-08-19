import unittest

from rag.database import get_connection
from rag.schema import create_schema


class RagSchemaTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        create_schema()

    def test_rag_chunks_table_exists(self):
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM information_schema.tables
                        WHERE table_name = 'rag_chunks'
                    );
                    """
                )

                result = cursor.fetchone()

        self.assertTrue(result[0])

    def test_embedding_column_has_correct_dimension(self):
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT format_type(a.atttypid, a.atttypmod)
                    FROM pg_attribute a
                    JOIN pg_class c ON a.attrelid = c.oid
                    WHERE c.relname = 'rag_chunks'
                      AND a.attname = 'embedding';
                    """
                )

                result = cursor.fetchone()

        self.assertEqual(result[0], "vector(1024)")


if __name__ == "__main__":
    unittest.main()