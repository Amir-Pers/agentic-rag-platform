"""
PostgreSQL Full-Text Search inspection tests.

These tests are intended for manual inspection of FTS behavior
on realistic Persian queries.

Run with:

    python -m unittest rag.tests.phase12.test_fts_inspect -v

Output:

    rag/tests/phase12/output/fts_inspection_results.txt
"""

import unittest
from pathlib import Path

from rag.retrieval.fts import retrieve_fts


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase12"
    / "output"
)

OUTPUT_FILE = OUTPUT_DIR / "fts_inspection_results.txt"


class PostgreSQLFTSInspectionTests(unittest.TestCase):
    """
    Manual inspection tests for PostgreSQL Full-Text Search.

    The goal is to inspect which chunks PostgreSQL considers
    most relevant for realistic queries.
    """

    TOP_K = 5

    QUERIES = [
        {
            "name": "Burj Al Arab royal suite",
            "query": "سوئیت سلطنتی",
        },
        {
            "name": "Burj Al Arab cancellation",
            "query": "شرایط لغو رزرو",
        },
        {
            "name": "Royal suite cancellation",
            "query": "سوئیت سلطنتی لغو رزرو",
        },
        {
            "name": "Cancellation penalty",
            "query": "لغو کمتر از 48 ساعت",
        },
        {
            "name": "Abbasi cancellation",
            "query": "رزرو هتل عباسی لغو",
        },
        {
            "name": "Refund policy",
            "query": "مبلغ رزرو غیرقابل استرداد",
        },
        {
            "name": "Free cancellation",
            "query": "لغو رایگان قبل از ورود",
        },
        {
            "name": "Hotel reservation",
            "query": "رزرو هتل",
        },
    ]

    @classmethod
    def setUpClass(cls):
        """Prepare the output file."""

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
                "POSTGRESQL FTS INSPECTION RESULTS\n"
            )
            file.write("=" * 100 + "\n\n")

    @classmethod
    def _write_query_results(
        cls,
        name: str,
        query: str,
        results: list[dict],
    ) -> None:
        """Write one query and its FTS results."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write("#" * 100 + "\n")
            file.write(f"QUERY: {name}\n")
            file.write("#" * 100 + "\n\n")

            file.write("SEARCH QUERY:\n")
            file.write(query)
            file.write("\n\n")

            file.write(
                f"TOP-K: {cls.TOP_K}\n"
            )

            file.write(
                f"RESULT COUNT: {len(results)}\n\n"
            )

            if not results:
                file.write("NO RESULTS\n\n")
                return

            for rank, result in enumerate(
                results,
                start=1,
            ):
                file.write("-" * 100 + "\n")

                file.write(
                    f"RANK: {rank}\n"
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

                file.write(
                    f"Score: {result['score']}\n"
                )

                content = result["content"] or ""

                file.write(
                    f"Content Length: "
                    f"{len(content)}\n"
                )

                file.write("\n")
                file.write("Content:\n")
                file.write(content)
                file.write("\n\n")

            file.write("\n")

    def test_inspect_real_queries(self):
        """
        Run realistic Persian queries through PostgreSQL FTS.

        The test verifies that the FTS function executes
        successfully and that returned results contain the
        expected metadata.

        Exact ranking and result selection are intentionally
        not asserted because this test is for inspection.
        """

        for case in self.QUERIES:
            with self.subTest(
                query=case["query"]
            ):
                results = retrieve_fts(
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

                for result in results:
                    self.assertIn(
                        "id",
                        result,
                    )

                    self.assertIn(
                        "document_id",
                        result,
                    )

                    self.assertIn(
                        "chunk_index",
                        result,
                    )

                    self.assertIn(
                        "content",
                        result,
                    )

                    self.assertIn(
                        "source",
                        result,
                    )

                    self.assertIn(
                        "page",
                        result,
                    )

                    self.assertIn(
                        "section",
                        result,
                    )

                    self.assertIn(
                        "score",
                        result,
                    )

                self._write_query_results(
                    name=case["name"],
                    query=case["query"],
                    results=results,
                )


if __name__ == "__main__":
    unittest.main()