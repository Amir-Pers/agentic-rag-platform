"""
Real BM25 retrieval integration tests.

These tests evaluate BM25 retrieval against the real indexed
hotel PDF corpus stored in PostgreSQL.

The test verifies:

    - BM25 returns relevant chunks for representative queries.
    - Retrieved chunks contain complete metadata.
    - Results are ordered by descending BM25 score.
    - The requested top_k limit is respected.
    - The actual retrieval results are persisted for manual inspection.

Run with:

    python -m unittest rag.tests.phase12.test_bm25_real_corpus -v

Output:

    rag/tests/phase12/output/bm25_test_results.txt
"""

import unittest
from pathlib import Path

from rag.retrieval.bm25 import retrieve_bm25


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase12"
    / "output"
)

OUTPUT_FILE = OUTPUT_DIR / "bm25_test_results.txt"


class BM25RealCorpusTests(unittest.TestCase):
    """Integration tests for BM25 retrieval on the real corpus."""

    QUERIES = [
        {
            "name": "Abbasi cancellation",
            "query": "لغو رزرو هتل عباسی",
            "expected_source": "abbasi.pdf",
        },
        {
            "name": "Burj Al Arab royal suite",
            "query": "سوئیت سلطنتی هتل برج العرب",
            "expected_source": "burj_al_arab.pdf",
        },
        {
            "name": "Hotel breakfast",
            "query": "صبحانه هتل",
            "expected_source": None,
        },
        {
            "name": "Hotel swimming pool",
            "query": "استخر هتل",
            "expected_source": None,
        },
    ]

    TOP_K = 5

    @classmethod
    def setUpClass(cls):
        """Prepare the output directory and result file."""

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
                "BM25 REAL CORPUS TEST RESULTS\n"
            )
            file.write("=" * 100 + "\n\n")

    @classmethod
    def _write_result(
        cls,
        name: str,
        query: str,
        results: list[dict],
    ) -> None:
        """Append one BM25 retrieval result to the output file."""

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

            file.write(
                f"RESULTS: {len(results)}\n\n"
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
                    f"Score: {result['score']:.6f}\n"
                )

                file.write(
                    f"Chunk ID: {result['id']}\n"
                )

                file.write(
                    f"Document ID: {result['document_id']}\n"
                )

                file.write(
                    f"Chunk Index: {result['chunk_index']}\n"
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

    def test_bm25_real_corpus(self):
        """
        Evaluate BM25 retrieval against representative real queries.
        """

        for case in self.QUERIES:
            with self.subTest(
                query=case["query"]
            ):
                results = retrieve_bm25(
                    query=case["query"],
                    top_k=self.TOP_K,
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
                    "BM25 results are not ordered by descending score.",
                )

                chunk_ids = [
                    result["id"]
                    for result in results
                ]

                self.assertEqual(
                    len(chunk_ids),
                    len(set(chunk_ids)),
                    "Duplicate chunk IDs were returned.",
                )

                for result in results:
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

                    self.assertGreater(
                        result["score"],
                        0,
                    )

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
                            "by BM25."
                        ),
                    )

                self._write_result(
                    name=case["name"],
                    query=case["query"],
                    results=results,
                )


if __name__ == "__main__":
    unittest.main()