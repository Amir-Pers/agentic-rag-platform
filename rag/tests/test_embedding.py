"""
Test the BGE-M3 embedding service.

Run with:

    python -m unittest rag.tests.test_embedding -v
"""

import unittest

from rag.embedding import embed_text


class EmbeddingTests(unittest.TestCase):

    def test_bge_m3_generates_1024_dimension_embedding(self):
        text = "شرایط لغو رزرو هتل چیست؟"

        embedding = embed_text(text)

        self.assertIsInstance(embedding, list)
        self.assertEqual(len(embedding), 1024)

        for value in embedding:
            self.assertIsInstance(value, float)


if __name__ == "__main__":
    unittest.main()