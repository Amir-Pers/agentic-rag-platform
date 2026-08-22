"""
Tests for the Phase 10 structured RAG pipeline.

These tests verify that:
- the RAG pipeline returns a structured RAGLLMResponse,
- retrieved chunk IDs are preserved in the LLM response,
- unanswerable questions can return an empty chunk ID list,
- retrieval and structured LLM calls are correctly orchestrated.

The LLM and retrieval layer are mocked, so these tests do not
require Ollama or PostgreSQL.

Run:
    python -m unittest rag.tests.phase10.test_rag_pipeline -v
"""

import unittest
from unittest.mock import MagicMock, patch

from rag.rag_pipeline import answer_question
from rag.response_schemas import RAGLLMResponse


class TestRAGPipeline(unittest.TestCase):

    @patch("rag.rag_pipeline.get_structured_llm")
    @patch("rag.rag_pipeline.retrieve")
    def test_returns_structured_rag_response(
        self,
        mock_retrieve,
        mock_get_structured_llm,
    ):
        mock_retrieve.return_value = [
            {
                "id": 17,
                "content": "مهمان باید کارت ملی ارائه دهد.",
                "source": "hotel_rules.pdf",
                "page": 2,
                "section": None,
                "distance": 0.18,
            }
        ]

        mock_llm = MagicMock()

        mock_llm.invoke.return_value = RAGLLMResponse(
            answer="مهمان باید کارت ملی ارائه دهد.",
            used_chunk_ids=[17],
        )

        mock_get_structured_llm.return_value = mock_llm

        result = answer_question(
            question="برای ورود چه مدرکی لازم است؟",
            top_k=5,
        )

        self.assertIsInstance(result, RAGLLMResponse)
        self.assertEqual(
            result.answer,
            "مهمان باید کارت ملی ارائه دهد.",
        )
        self.assertEqual(
            result.used_chunk_ids,
            [17],
        )

        mock_retrieve.assert_called_once_with(
            query="برای ورود چه مدرکی لازم است؟",
            top_k=5,
        )

        mock_get_structured_llm.assert_called_once_with(
            RAGLLMResponse,
        )

        mock_llm.invoke.assert_called_once()

    @patch("rag.rag_pipeline.get_structured_llm")
    @patch("rag.rag_pipeline.retrieve")
    def test_returns_empty_chunk_ids_for_unanswerable_response(
        self,
        mock_retrieve,
        mock_get_structured_llm,
    ):
        mock_retrieve.return_value = [
            {
                "id": 17,
                "content": "ساعت ورود هتل 14:00 است.",
                "source": "checkin_policy.pdf",
                "page": 1,
                "section": None,
                "distance": 0.65,
            }
        ]

        mock_llm = MagicMock()

        mock_llm.invoke.return_value = RAGLLMResponse(
            answer="اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
            used_chunk_ids=[],
        )

        mock_get_structured_llm.return_value = mock_llm

        result = answer_question(
            question="هتل چند اتاق دارد؟",
        )

        self.assertEqual(
            result.used_chunk_ids,
            [],
        )

        self.assertEqual(
            result.answer,
            "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
        )


if __name__ == "__main__":
    unittest.main()