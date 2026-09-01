"""
Integration tests for the keyword-search abstraction.

The keyword-search layer provides a single interface for
switching between BM25 and PostgreSQL Full-Text Search (FTS).

Run with:

    python -m unittest rag.tests.phase12.test_keyword_search -v
"""

import unittest

from rag.retrieval.keyword_search import retrieve_keyword


class KeywordSearchTests(unittest.TestCase):
    """Integration tests for the keyword-search abstraction."""

    TOP_K = 5

    BM25_QUERIES = [
        "لغو رزرو هتل عباسی",
        "سوئیت سلطنتی هتل برج العرب",
        "صبحانه هتل",
        "استخر هتل",
    ]

    FTS_QUERIES = [
        "لغو رزرو",
        "هتل",
        "صبحانه",
        "استخر",
    ]

    def test_bm25_engine_returns_results(self):
        """The keyword layer should successfully route to BM25."""

        for query in self.BM25_QUERIES:
            with self.subTest(query=query):
                results = retrieve_keyword(
                    query=query,
                    top_k=self.TOP_K,
                    engine="bm25",
                )

                self.assertIsInstance(
                    results,
                    list,
                )

                self.assertLessEqual(
                    len(results),
                    self.TOP_K,
                )

                self.assertGreater(
                    len(results),
                    0,
                    "BM25 returned no results.",
                )

    def test_fts_engine_returns_results(self):
        """The keyword layer should successfully route to PostgreSQL FTS."""

        for query in self.FTS_QUERIES:
            with self.subTest(query=query):
                results = retrieve_keyword(
                    query=query,
                    top_k=self.TOP_K,
                    engine="fts",
                )

                self.assertIsInstance(
                    results,
                    list,
                )

                self.assertLessEqual(
                    len(results),
                    self.TOP_K,
                )

                self.assertGreater(
                    len(results),
                    0,
                    "FTS returned no results.",
                )

    def test_results_have_common_metadata_contract(self):
        """
        BM25 and FTS results should expose the same metadata structure.

        The score calculation is engine-specific, but the result
        structure must remain compatible with the downstream pipeline.
        """

        required_keys = {
            "id",
            "document_id",
            "chunk_index",
            "content",
            "source",
            "page",
            "section",
            "score",
        }

        for engine in ("bm25", "fts"):
            with self.subTest(engine=engine):
                results = retrieve_keyword(
                    query="لغو رزرو",
                    top_k=self.TOP_K,
                    engine=engine,
                )

                self.assertGreater(
                    len(results),
                    0,
                    f"{engine} returned no results.",
                )

                for result in results:
                    self.assertTrue(
                        required_keys.issubset(
                            result.keys()
                        ),
                        (
                            f"{engine} result is missing keys: "
                            f"{required_keys - result.keys()}"
                        ),
                    )

    def test_top_k_is_respected(self):
        """The keyword-search abstraction must respect top_k."""

        for engine in ("bm25", "fts"):
            with self.subTest(engine=engine):
                results = retrieve_keyword(
                    query="هتل",
                    top_k=3,
                    engine=engine,
                )

                self.assertLessEqual(
                    len(results),
                    3,
                )

    def test_empty_query_raises_value_error(self):
        """An empty query must be rejected."""

        for engine in ("bm25", "fts"):
            with self.subTest(engine=engine):
                with self.assertRaises(ValueError):
                    retrieve_keyword(
                        query="",
                        top_k=self.TOP_K,
                        engine=engine,
                    )

                with self.assertRaises(ValueError):
                    retrieve_keyword(
                        query="   ",
                        top_k=self.TOP_K,
                        engine=engine,
                    )

    def test_invalid_top_k_raises_value_error(self):
        """top_k must be a positive integer."""

        for engine in ("bm25", "fts"):
            with self.subTest(engine=engine):
                with self.assertRaises(ValueError):
                    retrieve_keyword(
                        query="هتل",
                        top_k=0,
                        engine=engine,
                    )

                with self.assertRaises(ValueError):
                    retrieve_keyword(
                        query="هتل",
                        top_k=-1,
                        engine=engine,
                    )

    def test_invalid_engine_raises_value_error(self):
        """An unsupported keyword-search engine must be rejected."""

        with self.assertRaises(ValueError):
            retrieve_keyword(
                query="هتل",
                top_k=self.TOP_K,
                engine="invalid",
            )


if __name__ == "__main__":
    unittest.main()
