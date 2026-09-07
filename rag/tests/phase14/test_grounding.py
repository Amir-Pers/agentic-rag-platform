"""
Phase 14 tests for the RAG grounding layer.

This test suite verifies:

1. Standard refusal sentence removal.
2. Preservation of grounded answer content.
3. LLM-based grounding validation.
4. Rejection of partially unsupported answers.
5. Validation of required grounding inputs.

LLM-based tests use the currently configured LLM provider and model.
"""


import unittest

from rag.core.response_schemas import RAGGroundingResult
from rag.grounding.llm import LLMGroundingProvider
from rag.grounding.utils import (
    NOT_FOUND_MESSAGE,
    strip_refusal_sentences,
)


class TestGroundingUtils(unittest.TestCase):

    def test_strip_refusal_from_end(self):
        answer = (
            "ساعت ورود هتل ۱۵:۰۰ است. "
            f"{NOT_FOUND_MESSAGE}"
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود هتل ۱۵:۰۰ است.",
        )

    def test_strip_refusal_from_beginning(self):
        answer = (
            f"{NOT_FOUND_MESSAGE} "
            "ساعت ورود هتل ۱۵:۰۰ است."
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود هتل ۱۵:۰۰ است.",
        )

    def test_strip_refusal_from_middle(self):
        answer = (
            "ساعت ورود هتل ۱۵:۰۰ است. "
            f"{NOT_FOUND_MESSAGE} "
            "ساعت خروج ۱۲:۰۰ است."
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            (
                "ساعت ورود هتل ۱۵:۰۰ است. "
                "ساعت خروج ۱۲:۰۰ است."
            ),
        )

    def test_strip_multiple_refusals(self):
        answer = (
            f"{NOT_FOUND_MESSAGE} "
            "ساعت ورود ۱۵:۰۰ است. "
            f"{NOT_FOUND_MESSAGE}"
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود ۱۵:۰۰ است.",
        )

    def test_strip_refusal_only(self):
        answer = NOT_FOUND_MESSAGE

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "",
        )

    def test_answer_without_refusal_remains_unchanged(self):
        answer = "ساعت ورود هتل ۱۵:۰۰ است."

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            answer,
        )


class TestLLMGroundingProvider(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.provider = LLMGroundingProvider()

    def test_grounded_answer(self):
        result = self.provider.validate(
            question="ساعت ورود هتل چه زمانی است؟",
            context="ساعت ورود هتل ۱۵:۰۰ است.",
            answer="ساعت ورود هتل ۱۵:۰۰ است.",
        )

        self.assertIsInstance(
            result,
            RAGGroundingResult,
        )

        self.assertTrue(
            result.grounded,
        )

    def test_ungrounded_answer(self):
        result = self.provider.validate(
            question="ساعت ورود هتل چه زمانی است؟",
            context="ساعت ورود هتل ۱۵:۰۰ است.",
            answer=(
                "ساعت ورود هتل ۱۵:۰۰ است و صبحانه از ساعت "
                "۰۶:۰۰ تا ۱۱:۰۰ سرو می‌شود."
            ),
        )

        self.assertFalse(
            result.grounded,
        )

    def test_partially_supported_answer_is_ungrounded(self):
        result = self.provider.validate(
            question=(
                "ساعت ورود هتل چه زمانی است؟ "
                "و چرا آسمان آبی است؟"
            ),
            context="ساعت ورود هتل ۱۵:۰۰ است.",
            answer=(
                "ساعت ورود هتل ۱۵:۰۰ است. "
                "آسمان به دلیل پراکندگی نور آبی در جو دیده می‌شود."
            ),
        )

        self.assertFalse(
            result.grounded,
        )

    def test_empty_question_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Question must not be empty.",
        ):
            self.provider.validate(
                question="",
                context="ساعت ورود هتل ۱۵:۰۰ است.",
                answer="ساعت ورود هتل ۱۵:۰۰ است.",
            )

    def test_empty_context_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Context must not be empty.",
        ):
            self.provider.validate(
                question="ساعت ورود هتل چه زمانی است؟",
                context="",
                answer="ساعت ورود هتل ۱۵:۰۰ است.",
            )

    def test_empty_answer_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Answer must not be empty.",
        ):
            self.provider.validate(
                question="ساعت ورود هتل چه زمانی است؟",
                context="ساعت ورود هتل ۱۵:۰۰ است.",
                answer="",
            )


if __name__ == "__main__":
    unittest.main()