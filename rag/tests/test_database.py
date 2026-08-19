import unittest

from rag.database import get_connection


class DatabaseConnectionTests(unittest.TestCase):

    def test_database_connection(self):
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                result = cursor.fetchone()

        self.assertEqual(result[0], 1)


if __name__ == "__main__":
    unittest.main()
    