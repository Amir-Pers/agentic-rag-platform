"""
Integration tests for PostgreSQL Full-Text Search.

These tests use the real PostgreSQL database and the actual
ingested hotel chunks.

Run with:

    python -m unittest rag.tests.phase12.test_fts -v
"""

import unittest

from rag.retrieval.fts import retrieve_fts


class PostgreSQLFTSTests(unittest.TestCase):
    """Integration tests for PostgreSQL Full-Text Search."""

    def test_empty_query_raises_value_error(self):
        """An empty query must be rejected."""

        with self.assertRaises(ValueError):
            retrieve_fts("")

        with self.assertRaises(ValueError):
            retrieve_fts("   ")

    def test_invalid_top_k_raises_value_error(self):
        """top_k must be a positive integer."""

        with self.assertRaises(ValueError):
            retrieve_fts(
                "هتل",
                top_k=0,
            )

        with self.assertRaises(ValueError):
            retrieve_fts(
                "هتل",
                top_k=-1,
            )

    def test_fts_finds_burj_al_arab_royal_suite(self):
        """
        PostgreSQL FTS should find the chunk containing
        the Burj Al Arab royal suite cancellation policy.
        """

        results = retrieve_fts(
            query="سوئیت سلطنتی",
            top_k=5,
        )

        self.assertGreater(
            len(results),
            0,
            "FTS returned no results.",
        )

        self.assertEqual(
            results[0]["source"],
            "burj_al_arab.pdf",
        )

        self.assertIn(
            "سوئیت سلطنتی",
            results[0]["content"],
        )

    def test_fts_finds_cancellation_policy(self):
        """
        A lexical query for cancellation should retrieve
        cancellation-related chunks.
        """

        results = retrieve_fts(
            query="لغو رزرو",
            top_k=5,
        )

        self.assertGreater(
            len(results),
            0,
            "FTS returned no results.",
        )

        sources = {
            result["source"]
            for result in results
        }

        self.assertTrue(
            any(
                source.endswith(".pdf")
                for source in sources
            ),
            "FTS results did not contain valid source filenames.",
        )

        self.assertTrue(
            any(
                "لغو" in result["content"]
                for result in results
            ),
            "FTS did not retrieve cancellation-related content.",
        )

    def test_fts_returns_complete_metadata(self):
        """
        Every FTS result must preserve the complete chunk metadata
        required by the downstream retrieval pipeline.
        """

        results = retrieve_fts(
            query="هتل",
            top_k=5,
        )

        self.assertGreater(
            len(results),
            0,
            "FTS returned no results.",
        )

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

        for result in results:
            self.assertTrue(
                required_keys.issubset(result.keys()),
                (
                    "FTS result is missing metadata: "
                    f"{required_keys - result.keys()}"
                ),
            )

            self.assertGreater(
                result["id"],
                0,
            )

            self.assertGreater(
                result["document_id"],
                0,
            )

            self.assertGreaterEqual(
                result["chunk_index"],
                0,
            )

            self.assertGreaterEqual(
                result["page"],
                1,
            )

            self.assertTrue(
                result["source"].strip(),
            )

            self.assertTrue(
                result["content"].strip(),
            )

            self.assertIsNotNone(
                result["score"],
            )

    def test_fts_respects_top_k(self):
        """FTS must never return more than top_k results."""

        results = retrieve_fts(
            query="هتل",
            top_k=3,
        )

        self.assertLessEqual(
            len(results),
            3,
        )

    def test_fts_results_are_ordered_by_score(self):
        """
        FTS results must be ordered by descending relevance score.

        Ties are resolved deterministically by document_id and
        chunk_index in the SQL query.
        """

        results = retrieve_fts(
            query="لغو رزرو",
            top_k=5,
        )

        self.assertGreater(
            len(results),
            0,
            "FTS returned no results.",
        )

        scores = [
            result["score"]
            for result in results
        ]

        self.assertEqual(
            scores,
            sorted(
                scores,
                reverse=True,
            ),
        )

    def test_fts_returns_empty_for_unknown_query(self):
        """
        A query containing a completely unknown term should
        return no matching chunks.
        """

        results = retrieve_fts(
            query="کلمهکاملاًناموجودبرایآزمایش",
            top_k=5,
        )

        self.assertEqual(
            results,
            [],
        )

    def test_fts_returns_empty_list_for_no_match(self):
        """
        FTS should return an empty list when the query
        matches no indexed document chunk.
        """
        results = retrieve_fts(
            "عبارت کاملاً ناشناخته برای تست",
            top_k=5,
        )

        self.assertEqual(results, [])
        self.assertIsInstance(results, list)


if __name__ == "__main__":
    unittest.main()