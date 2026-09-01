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

from rag.core.response_schemas import RAGLLMResponse, RAGSource, RAGResponse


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

    def test_accepts_valid_source(self):
        source = RAGSource(
            chunk_id=20,
            source="checkin_policy.pdf",
            page=2,
            section=None,
            content="ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        )

        self.assertEqual(source.chunk_id, 20)
        self.assertEqual(source.source, "checkin_policy.pdf")
        self.assertEqual(source.page, 2)
        self.assertIsNone(source.section)


    def test_accepts_valid_rag_response(self):
        response = RAGResponse(
            answer="ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
            sources=[
                RAGSource(
                    chunk_id=20,
                    source="checkin_policy.pdf",
                    page=2,
                    section=None,
                    content="ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
                )
            ],
        )

        self.assertEqual(
            response.answer,
            "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        )

        self.assertEqual(
            len(response.sources),
            1,
        )

        self.assertEqual(
            response.sources[0].chunk_id,
            20,
        )


    def test_allows_empty_sources(self):
        response = RAGResponse(
            answer="اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
            sources=[],
        )

        self.assertEqual(response.sources, [])

    def test_rejects_invalid_source_chunk_id_type(self):
        with self.assertRaises(Exception):
            RAGSource(
                chunk_id="20",
                source="checkin_policy.pdf",
                page=2,
                section=None,
                content="test",
            )

    def test_rejects_invalid_source_page_type(self):
        with self.assertRaises(Exception):
            RAGSource(
                chunk_id=20,
                source="checkin_policy.pdf",
                page="2",
                section=None,
                content="test",
            )


if __name__ == "__main__":
    unittest.main()