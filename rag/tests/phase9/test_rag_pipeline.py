"""
Test the Basic RAG pipeline orchestration.

This test verifies that:
- The user question is passed to the retriever.
- Retrieved chunks are converted into context.
- The context and question are passed to the RAG prompt.
- The generated prompt is passed to Qwen3-8B.
- The generated answer is returned.

External services such as BGE-M3, PostgreSQL, and Qwen3-8B
are mocked so that this test only verifies pipeline orchestration.

Run with:

    python -m unittest rag.tests.phase9.test_rag_pipeline -v
"""

import unittest
from unittest.mock import MagicMock, patch

from rag.core.rag_pipeline import answer_question


class TestAnswerQuestion(unittest.TestCase):

    @patch("rag.rag_pipeline.get_llm")
    @patch("rag.rag_pipeline.build_rag_prompt")
    @patch("rag.rag_pipeline.retrieve")
    def test_runs_complete_rag_pipeline(
        self,
        mock_retrieve,
        mock_build_prompt,
        mock_get_llm,
    ):
        mock_retrieve.return_value = [
            {
                "id": 1,
                "content": "ساعت ورود استاندارد هتل ۱۴:۰۰ است.",
                "source": "checkin_policy.pdf",
                "page": 1,
                "section": None,
                "distance": 0.2,
            },
            {
                "id": 2,
                "content": "پذیرش هتل به صورت ۲۴ ساعته فعال است.",
                "source": "checkin_policy.pdf",
                "page": 2,
                "section": None,
                "distance": 0.3,
            },
        ]

        mock_build_prompt.return_value = "generated rag prompt"

        mock_response = MagicMock()
        mock_response.content = "ساعت ورود استاندارد هتل ۱۴:۰۰ است."

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        mock_get_llm.return_value = mock_llm

        question = "ساعت ورود استاندارد هتل چه زمانی است؟"

        result = answer_question(
            question=question,
            top_k=2,
        )

        self.assertEqual(
            result,
            "ساعت ورود استاندارد هتل ۱۴:۰۰ است.",
        )

        mock_retrieve.assert_called_once_with(
            query=question,
            top_k=2,
        )

        mock_build_prompt.assert_called_once_with(
            context=(
                "ساعت ورود استاندارد هتل ۱۴:۰۰ است.\n\n"
                "پذیرش هتل به صورت ۲۴ ساعته فعال است."
            ),
            question=question,
        )

        mock_llm.invoke.assert_called_once_with(
            "generated rag prompt"
        )

    def test_rejects_empty_question(self):
        with self.assertRaises(ValueError):
            answer_question("")

    def test_rejects_whitespace_only_question(self):
        with self.assertRaises(ValueError):
            answer_question("   ")


if __name__ == "__main__":
    unittest.main()