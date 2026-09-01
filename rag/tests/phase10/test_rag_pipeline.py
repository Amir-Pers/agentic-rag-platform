"""
Tests for the source-aware RAG pipeline.

These tests verify that:
- the pipeline returns a RAGResponse,
- the LLM answer is preserved,
- LLM-selected chunk IDs are mapped to retrieved sources,
- unanswerable responses can return an empty source list,
- invalid LLM chunk IDs are rejected,
- empty questions are rejected.

Run:
    python -m unittest rag.tests.phase10.test_rag_pipeline -v
"""

import unittest
from unittest.mock import patch

from rag.core.response_schemas import RAGLLMResponse, RAGResponse
from rag.core.rag_pipeline import answer_question


RETRIEVED_CHUNKS = [
    {
        "id": 20,
        "content": "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        "source": "checkin_policy.pdf",
        "page": 2,
        "section": None,
        "distance": 0.28,
    },
    {
        "id": 17,
        "content": "پذیرش هتل به صورت ۲۴ ساعته فعال است.",
        "source": "checkin_policy.pdf",
        "page": 1,
        "section": None,
        "distance": 0.30,
    },
    {
        "id": 38,
        "content": "ساعت خروج تا ۱۲:۰۰ ظهر است.",
        "source": "hotel_rules.pdf",
        "page": 2,
        "section": None,
        "distance": 0.31,
    },
]


class TestRAGPipeline(unittest.TestCase):

    @patch("rag.rag_pipeline.get_structured_llm")
    @patch("rag.rag_pipeline.build_rag_prompt")
    @patch("rag.rag_pipeline.build_rag_context")
    @patch("rag.rag_pipeline.retrieve")
    def test_returns_structured_rag_response(
        self,
        mock_retrieve,
        mock_build_context,
        mock_build_prompt,
        mock_get_llm,
    ):
        mock_retrieve.return_value = RETRIEVED_CHUNKS

        mock_build_context.return_value = "retrieved context"
        mock_build_prompt.return_value = "rag prompt"

        mock_llm = mock_get_llm.return_value
        mock_llm.invoke.return_value = RAGLLMResponse(
            answer="ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
            used_chunk_ids=[20, 17],
        )

        result = answer_question(
            question="ساعت ورود استاندارد هتل چه زمانی است؟",
            top_k=5,
        )

        self.assertIsInstance(result, RAGResponse)

        self.assertEqual(
            result.answer,
            "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        )

        self.assertEqual(
            [source.chunk_id for source in result.sources],
            [20, 17],
        )

        self.assertEqual(
            result.sources[0].source,
            "checkin_policy.pdf",
        )

        self.assertEqual(
            result.sources[0].page,
            2,
        )

        mock_retrieve.assert_called_once_with(
            query="ساعت ورود استاندارد هتل چه زمانی است؟",
            top_k=5,
        )

    @patch("rag.rag_pipeline.get_structured_llm")
    @patch("rag.rag_pipeline.build_rag_prompt")
    @patch("rag.rag_pipeline.build_rag_context")
    @patch("rag.rag_pipeline.retrieve")
    def test_returns_empty_sources_for_unanswerable_response(
        self,
        mock_retrieve,
        mock_build_context,
        mock_build_prompt,
        mock_get_llm,
    ):
        mock_retrieve.return_value = RETRIEVED_CHUNKS

        mock_build_context.return_value = "retrieved context"
        mock_build_prompt.return_value = "rag prompt"

        mock_llm = mock_get_llm.return_value
        mock_llm.invoke.return_value = RAGLLMResponse(
            answer="اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
            used_chunk_ids=[],
        )

        result = answer_question(
            question="هتل چند اتاق دارد؟",
        )

        self.assertIsInstance(result, RAGResponse)

        self.assertEqual(
            result.answer,
            "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست.",
        )

        self.assertEqual(
            result.sources,
            [],
        )

    @patch("rag.rag_pipeline.get_structured_llm")
    @patch("rag.rag_pipeline.build_rag_prompt")
    @patch("rag.rag_pipeline.build_rag_context")
    @patch("rag.rag_pipeline.retrieve")
    def test_rejects_llm_chunk_id_not_in_retrieval(
        self,
        mock_retrieve,
        mock_build_context,
        mock_build_prompt,
        mock_get_llm,
    ):
        mock_retrieve.return_value = RETRIEVED_CHUNKS

        mock_build_context.return_value = "retrieved context"
        mock_build_prompt.return_value = "rag prompt"

        mock_llm = mock_get_llm.return_value
        mock_llm.invoke.return_value = RAGLLMResponse(
            answer="یک پاسخ",
            used_chunk_ids=[999],
        )

        with self.assertRaises(ValueError):
            answer_question(
                question="یک سؤال",
            )

    def test_rejects_empty_question(self):
        with self.assertRaises(ValueError):
            answer_question("")

    def test_rejects_whitespace_only_question(self):
        with self.assertRaises(ValueError):
            answer_question("   ")


if __name__ == "__main__":
    unittest.main()