"""
Tests for the structured RAG LLM response schema.

These tests verify that:
- valid RAG responses are accepted,
- unanswerable responses can contain an empty chunk ID list,
- chunk IDs must be strict integers.

Run:
    python -m unittest rag.tests.phase10.test_response_schemas -v
"""

import unittest

from rag.response_schemas import RAGLLMResponse


class TestRAGLLMResponse(unittest.TestCase):

    def test_accepts_valid_response(self):
        response = RAGLLMResponse(
            answer="پاسخ تست",
            used_chunk_ids=[1, 3, 5],
        )

        self.assertEqual(response.answer, "پاسخ تست")
        self.assertEqual(response.used_chunk_ids, [1, 3, 5])

    def test_allows_empty_chunk_ids(self):
        response = RAGLLMResponse(
            answer="اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
            used_chunk_ids=[],
        )

        self.assertEqual(response.used_chunk_ids, [])

    def test_rejects_invalid_chunk_id_type(self):
        with self.assertRaises(Exception):
            RAGLLMResponse(
                answer="پاسخ تست",
                used_chunk_ids=["17"],
            )


if __name__ == "__main__":
    unittest.main()