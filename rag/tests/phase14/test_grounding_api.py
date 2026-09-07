"""
Phase 14 integration tests for the API-based RAG grounding layer.

This test suite verifies the grounding provider against the
configured OpenAI-compatible API.

The tests require valid grounding API configuration in .env.

Run with:
    python -m unittest rag.tests.phase14.test_grounding_api -v
"""


import unittest

from rag.core.config import (
    GROUNDING_PROVIDER,
)
from rag.core.response_schemas import RAGGroundingResult
from rag.grounding.service import get_grounding_provider


class TestGroundingAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if GROUNDING_PROVIDER != "api":
            raise unittest.SkipTest(
                "GROUNDING_PROVIDER is not set to 'api'."
            )

        cls.provider = get_grounding_provider()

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

        self.assertIsInstance(
            result,
            RAGGroundingResult,
        )

        self.assertFalse(
            result.grounded,
        )

    def test_partially_supported_answer(self):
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

        self.assertIsInstance(
            result,
            RAGGroundingResult,
        )

        self.assertFalse(
            result.grounded,
        )


if __name__ == "__main__":
    unittest.main()
