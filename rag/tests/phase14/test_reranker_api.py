"""
Phase 14 integration tests for the API-based reranker.

This test suite verifies the configured OpenAI-compatible
reranking API using the NVIDIA Llama Nemotron reranker.

Run with:
    python -m unittest rag.tests.phase14.test_reranker_api -v
"""


import unittest

from rag.core.config import (
    RERANKER_API_BASE_URL,
    RERANKER_API_KEY,
    RERANKER_MODEL,
)
from rag.reranker.openai_compatible import (
    OpenAICompatibleRerankerClient,
)


class TestRerankerAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not RERANKER_API_BASE_URL:
            raise unittest.SkipTest(
                "RERANKER_API_BASE_URL is not configured."
            )

        if not RERANKER_API_KEY:
            raise unittest.SkipTest(
                "RERANKER_API_KEY is not configured."
            )

        cls.client = OpenAICompatibleRerankerClient()

    def test_rerank_related_documents(self):
        results = self.client.rerank(
            query="قوانین ساعت ورود و خروج هتل چیست؟",
            documents=[
                "ساعت ورود هتل ۱۵:۰۰ و ساعت خروج ۱۲:۰۰ است.",
                "هتل دارای چندین رستوران و امکانات تفریحی است.",
                "هتل در شهر دبی واقع شده است.",
            ],
            model=RERANKER_MODEL,
            top_n=3,
        )

        self.assertIsInstance(
            results,
            list,
        )

        self.assertEqual(
            len(results),
            3,
        )

        self.assertEqual(
            results[0]["index"],
            0,
        )

    def test_rerank_unrelated_documents(self):
        results = self.client.rerank(
            query="الگوریتم Merge Sort چگونه کار می‌کند؟",
            documents=[
                "ساعت ورود هتل ۱۵:۰۰ و ساعت خروج ۱۲:۰۰ است.",
                "هتل دارای ساحل خصوصی و استخر است.",
                "صبحانه از ساعت ۰۶:۰۰ تا ۱۱:۰۰ سرو می‌شود.",
            ],
            model=RERANKER_MODEL,
            top_n=3,
        )

        self.assertIsInstance(
            results,
            list,
        )

        self.assertEqual(
            len(results),
            3,
        )

        for result in results:
            self.assertIn(
                "index",
                result,
            )

            self.assertIn(
                "relevance_score",
                result,
            )

    def test_top_n_is_respected(self):
        results = self.client.rerank(
            query="ساعت ورود هتل چه زمانی است؟",
            documents=[
                "ساعت ورود هتل ۱۵:۰۰ است.",
                "هتل دارای رستوران‌های مختلف است.",
                "هتل دارای ساحل خصوصی است.",
            ],
            model=RERANKER_MODEL,
            top_n=1,
        )

        self.assertEqual(
            len(results),
            1,
        )

        self.assertEqual(
            results[0]["index"],
            0,
        )


if __name__ == "__main__":
    unittest.main()