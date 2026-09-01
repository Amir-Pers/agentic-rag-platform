"""
Integration tests for hybrid retrieval on the real corpus.

The test combines:
    - Semantic retrieval
    - Keyword retrieval
    - Score fusion

and verifies the final ranked candidate pool.

Run with:

    python -m unittest rag.tests.phase12.test_hybrid_search_real_corpus_bm25 -v

Output:

    rag/tests/phase12/output/hybrid_search_test_results_bm25.txt
"""

import unittest
from pathlib import Path

from rag.retrieval.hybrid_search import retrieve_hybrid


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase12"
    / "output"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "hybrid_search_test_results_bm25.txt"
)


class HybridSearchRealCorpusTests(unittest.TestCase):
    """Integration tests for hybrid retrieval."""

    KEYWORD_ENGINE = "bm25"

    SEMANTIC_TOP_K = 5
    KEYWORD_TOP_K = 5

    SEMANTIC_WEIGHT = 0.80
    KEYWORD_WEIGHT = 0.20

    QUERIES = [
        {
            "name": "Abbasi cancellation",
            "query": (
                "اگر کمتر از ۴۸ ساعت قبل از ورود رزرو "
                "هتل عباسی را لغو کنم چه جریمه‌ای دارد؟"
            ),
            "expected_source": "abbasi.pdf",
        },
        {
            "name": "Abbasi facilities",
            "query": "هتل عباسی چه امکاناتی دارد؟",
            "expected_source": "abbasi.pdf",
        },
        {
            "name": "Burj Al Arab cancellation",
            "query": (
                "شرایط لغو رزرو سوئیت سلطنتی "
                "برج العرب چیست؟"
            ),
            "expected_source": "burj_al_arab.pdf",
        },
        {
            "name": "Burj Al Arab check-in",
            "query": (
                "ساعت ورود و خروج هتل برج العرب "
                "چه زمانی است؟"
            ),
            "expected_source": "burj_al_arab.pdf",
        },
        {
            "name": "Chamran rules",
            "query": (
                "قوانین اقامت و استفاده از امکانات "
                "هتل چمران چیست؟"
            ),
            "expected_source": "chamran.pdf",
        },
        {
            "name": "Dariush breakfast",
            "query": (
                "صبحانه هتل داریوش چه ساعتی سرو می‌شود "
                "و شامل چه چیزهایی است؟"
            ),
            "expected_source": "dariush.pdf",
        },
        {
            "name": "Dariush cancellation",
            "query": (
                "شرایط لغو رزرو هتل داریوش چیست؟"
            ),
            "expected_source": "dariush.pdf",
        },
        {
            "name": "Darvishi breakfast",
            "query": (
                "صبحانه هتل درویشی چه شرایطی دارد؟"
            ),
            "expected_source": "darvishi.pdf",
        },
        {
            "name": "Darvishi check-in",
            "query": (
                "ساعت ورود و خروج هتل درویشی "
                "چه زمانی است؟"
            ),
            "expected_source": "darvishi.pdf",
        },
        {
            "name": "Espinas Palace facilities",
            "query": (
                "هتل اسپیناس پالاس چه امکانات و "
                "خدماتی دارد؟"
            ),
            "expected_source": "espinas_palace.pdf",
        },
        {
            "name": "Espinas Palace rules",
            "query": (
                "قوانین اقامت در هتل اسپیناس پالاس چیست؟"
            ),
            "expected_source": "espinas_palace.pdf",
        },
        {
            "name": "Four Seasons breakfast",
            "query": (
                "صبحانه هتل فور سیزنز باکو "
                "چه ساعتی سرو می‌شود؟"
            ),
            "expected_source": "four_seasons_baku.pdf",
        },
        {
            "name": "Ghasre Talaee cancellation",
            "query": (
                "شرایط لغو رزرو هتل قصر طلایی چیست؟"
            ),
            "expected_source": "ghasre_talaee.pdf",
        },
        {
            "name": "Hilton Istanbul facilities",
            "query": (
                "هتل هیلتون استانبول چه امکاناتی دارد؟"
            ),
            "expected_source": "hilton_istanbul.pdf",
        },
        {
            "name": "Parsian Azadi check-in",
            "query": (
                "ساعت ورود و خروج هتل پارسیان آزادی چیست؟"
            ),
            "expected_source": "parsian_azadi.pdf",
        },
    ]

    @classmethod
    def setUpClass(cls):
        """Prepare output directory and result file."""

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        cls.output_file = OUTPUT_FILE

        with cls.output_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(
                "HYBRID SEARCH REAL CORPUS TEST RESULTS\n"
            )
            file.write("=" * 100 + "\n\n")

    @classmethod
    def _write_result(
        cls,
        name: str,
        query: str,
        results: list[dict],
    ) -> None:
        """Append one hybrid retrieval result to the output file."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write("#" * 100 + "\n")
            file.write(f"TEST: {name}\n")
            file.write("#" * 100 + "\n\n")

            file.write("QUERY:\n")
            file.write(query)
            file.write("\n\n")

            file.write("CONFIGURATION:\n")
            file.write(
                f"Semantic Top-K: {cls.SEMANTIC_TOP_K}\n"
            )
            file.write(
                f"Keyword Top-K: {cls.KEYWORD_TOP_K}\n"
            )
            file.write(
                f"Semantic Weight: {cls.SEMANTIC_WEIGHT:.2f}\n"
            )
            file.write(
                f"Keyword Weight: {cls.KEYWORD_WEIGHT:.2f}\n"
            )
            file.write(
                f"Keyword Engine: {cls.KEYWORD_ENGINE}\n"
            )
            file.write("\n")

            file.write(
                f"RESULT COUNT: {len(results)}\n\n"
            )

            for rank, result in enumerate(
                results,
                start=1,
            ):
                file.write("-" * 100 + "\n")

                file.write(
                    f"Rank: {rank}\n"
                )

                file.write(
                    f"Hybrid Score: "
                    f"{result['hybrid_score']:.6f}\n"
                )

                file.write(
                    f"Semantic Score: "
                    f"{result['semantic_score']:.6f}\n"
                )

                file.write(
                    f"Keyword Score: "
                    f"{result['keyword_score']:.6f}\n"
                )

                file.write(
                    f"Distance: "
                    f"{result.get('distance')}\n"
                )

                file.write(
                    f"Original Keyword Score: "
                    f"{result.get('score')}\n"
                )

                file.write(
                    f"Chunk ID: {result['id']}\n"
                )

                file.write(
                    f"Document ID: "
                    f"{result['document_id']}\n"
                )

                file.write(
                    f"Chunk Index: "
                    f"{result['chunk_index']}\n"
                )

                file.write(
                    f"Source: {result['source']}\n"
                )

                file.write(
                    f"Page: {result['page']}\n"
                )

                file.write(
                    f"Section: {result['section']}\n"
                )

                file.write("\n")
                file.write("Content:\n")
                file.write(result["content"])
                file.write("\n\n")

            file.write("\n")

    def test_hybrid_real_corpus(self):
        """
        Evaluate hybrid retrieval against representative
        queries from the real corpus.
        """

        for case in self.QUERIES:
            with self.subTest(
                query=case["query"]
            ):
                results = retrieve_hybrid(
                    query=case["query"],
                    semantic_top_k=self.SEMANTIC_TOP_K,
                    keyword_top_k=self.KEYWORD_TOP_K,
                    keyword_engine=self.KEYWORD_ENGINE,
                )

                # --------------------------------------------------
                # Basic contract
                # --------------------------------------------------

                self.assertIsInstance(
                    results,
                    list,
                )

                self.assertGreater(
                    len(results),
                    0,
                    "Hybrid retrieval returned no results.",
                )

                # Candidate pool can contain at most the union
                # of semantic and keyword results.
                self.assertLessEqual(
                    len(results),
                    self.SEMANTIC_TOP_K
                    + self.KEYWORD_TOP_K,
                )

                # --------------------------------------------------
                # Duplicate protection
                # --------------------------------------------------

                chunk_ids = [
                    result["id"]
                    for result in results
                ]

                self.assertEqual(
                    len(chunk_ids),
                    len(set(chunk_ids)),
                    "Hybrid retrieval returned duplicate chunk IDs.",
                )

                # --------------------------------------------------
                # Ranking
                # --------------------------------------------------

                hybrid_scores = [
                    result["hybrid_score"]
                    for result in results
                ]

                self.assertEqual(
                    hybrid_scores,
                    sorted(
                        hybrid_scores,
                        reverse=True,
                    ),
                    (
                        "Hybrid results are not ordered "
                        "by descending hybrid_score."
                    ),
                )

                # --------------------------------------------------
                # Metadata + fusion fields
                # --------------------------------------------------

                required_keys = {
                    "id",
                    "document_id",
                    "chunk_index",
                    "content",
                    "source",
                    "page",
                    "section",
                    "semantic_score",
                    "keyword_score",
                    "hybrid_score",
                }

                for result in results:
                    self.assertTrue(
                        required_keys.issubset(
                            result.keys()
                        ),
                        (
                            "Hybrid result is missing fields: "
                            f"{required_keys - result.keys()}"
                        ),
                    )

                    self.assertIsInstance(
                        result["id"],
                        int,
                    )

                    self.assertGreater(
                        result["id"],
                        0,
                    )

                    self.assertIsInstance(
                        result["document_id"],
                        int,
                    )

                    self.assertGreater(
                        result["document_id"],
                        0,
                    )

                    self.assertIsInstance(
                        result["chunk_index"],
                        int,
                    )

                    self.assertGreaterEqual(
                        result["chunk_index"],
                        0,
                    )

                    self.assertIsInstance(
                        result["content"],
                        str,
                    )

                    self.assertTrue(
                        result["content"].strip(),
                    )

                    self.assertIsInstance(
                        result["source"],
                        str,
                    )

                    self.assertTrue(
                        result["source"].strip(),
                    )

                    self.assertIsInstance(
                        result["page"],
                        int,
                    )

                    self.assertGreaterEqual(
                        result["page"],
                        1,
                    )

                    self.assertGreaterEqual(
                        result["semantic_score"],
                        0.0,
                    )

                    self.assertGreaterEqual(
                        result["keyword_score"],
                        0.0,
                    )

                    self.assertGreaterEqual(
                        result["hybrid_score"],
                        0.0,
                    )

                # --------------------------------------------------
                # Expected document
                # --------------------------------------------------

                if case["expected_source"] is not None:
                    source_names = {
                        result["source"]
                        for result in results
                    }

                    self.assertIn(
                        case["expected_source"],
                        source_names,
                        (
                            "Expected document was not retrieved "
                            "by hybrid search."
                        ),
                    )

                # --------------------------------------------------
                # Persist actual results for inspection
                # --------------------------------------------------

                self._write_result(
                    name=case["name"],
                    query=case["query"],
                    results=results,
                )

    def test_empty_query_raises_value_error(self):
        """An empty query must be rejected."""

        with self.assertRaises(ValueError):
            retrieve_hybrid("")

        with self.assertRaises(ValueError):
            retrieve_hybrid("   ")

    def test_invalid_semantic_top_k_raises_value_error(self):
        """Semantic top_k must be positive."""

        with self.assertRaises(ValueError):
            retrieve_hybrid(
                query="هتل",
                semantic_top_k=0,
            )

        with self.assertRaises(ValueError):
            retrieve_hybrid(
                query="هتل",
                semantic_top_k=-1,
            )

    def test_invalid_keyword_top_k_raises_value_error(self):
        """Keyword top_k must be positive."""

        with self.assertRaises(ValueError):
            retrieve_hybrid(
                query="هتل",
                keyword_top_k=0,
            )

        with self.assertRaises(ValueError):
            retrieve_hybrid(
                query="هتل",
                keyword_top_k=-1,
            )


if __name__ == "__main__":
    unittest.main()