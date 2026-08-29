"""
Integration tests for the Jina reranker.

The test communicates with a running llama.cpp server
hosting the Jina reranker model.

The test verifies:

    - Successful reranking
    - Candidate ordering
    - Reranker score preservation
    - Candidate metadata preservation
    - Top-K behavior

Required server:

    http://127.0.0.1:8082

Run with:

    python -m unittest rag.tests.phase12.test_jina_reranker -v

Output:

    rag/tests/phase12/output/jina_reranker_test_results.txt
"""

import os
import unittest

from rag.reranker.jina import JinaReranker
from rag.reranker.llama_cpp import LlamaCppClient


OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "output",
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "jina_reranker_test_results.txt",
)


class TestJinaReranker(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = LlamaCppClient(
            base_url="http://127.0.0.1:8082",
            timeout=120,
        )

        cls.reranker = JinaReranker(
            client=cls.client,
        )

        cls.query = (
            "لغو رزرو هتل عباسی"
        )

        cls.candidates = [
            {
                "id": 5,
                "document_id": 1,
                "chunk_index": 3,
                "content": (
                    "شرایط لغو رزرو هتل عباسی "
                    "شامل جریمه و قوانین لغو است."
                ),
                "source": "abbasi.pdf",
                "page": 12,
                "section": "شرایط لغو رزرو",
                "hybrid_score": 0.79,
            },
            {
                "id": 8,
                "document_id": 2,
                "chunk_index": 4,
                "content": (
                    "هتل امکانات ورزشی، "
                    "استخر و رستوران دارد."
                ),
                "source": "burj_al_arab.pdf",
                "page": 7,
                "section": "امکانات",
                "hybrid_score": 0.73,
            },
            {
                "id": 12,
                "document_id": 1,
                "chunk_index": 5,
                "content": (
                    "شرایط لغو رزرو هتل دیگری "
                    "بر اساس زمان ورود تعیین می‌شود."
                ),
                "source": "abbasi.pdf",
                "page": 13,
                "section": "رزرو",
                "hybrid_score": 0.67,
            },
        ]

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True,
        )

    def test_jina_reranking(self):
        results = self.reranker.rerank(
            query=self.query,
            candidates=self.candidates,
            top_k=3,
        )

        self.assertGreater(
            len(results),
            0,
        )

        self.assertLessEqual(
            len(results),
            3,
        )

        result_ids = {
            result["id"]
            for result in results
        }

        self.assertEqual(
            result_ids,
            {5, 8, 12},
        )

        for result in results:

            self.assertIn(
                "reranker_score",
                result,
            )

            self.assertIsInstance(
                result["reranker_score"],
                (int, float),
            )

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
                "hybrid_score",
                result,
            )

        self.assertEqual(
            results[0]["id"],
            5,
        )

        first_result = results[0]

        self.assertEqual(
            first_result["document_id"],
            1,
        )

        self.assertEqual(
            first_result["chunk_index"],
            3,
        )

        self.assertEqual(
            first_result["source"],
            "abbasi.pdf",
        )

        self.assertEqual(
            first_result["page"],
            12,
        )

        self.assertEqual(
            first_result["section"],
            "شرایط لغو رزرو",
        )

        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8",
        ) as output:

            output.write(
                "Jina Reranker Integration Test\n"
            )

            output.write(
                "================================\n\n"
            )

            output.write(
                f"Query: {self.query}\n\n"
            )

            for rank, result in enumerate(
                results,
                start=1,
            ):
                output.write(
                    f"Rank: {rank}\n"
                )

                output.write(
                    f"Reranker Score: "
                    f"{result['reranker_score']}\n"
                )

                output.write(
                    f"Chunk ID: "
                    f"{result['id']}\n"
                )

                output.write(
                    f"Document ID: "
                    f"{result['document_id']}\n"
                )

                output.write(
                    f"Chunk Index: "
                    f"{result['chunk_index']}\n"
                )

                output.write(
                    f"Source: "
                    f"{result['source']}\n"
                )

                output.write(
                    f"Page: "
                    f"{result['page']}\n"
                )

                output.write(
                    f"Section: "
                    f"{result['section']}\n"
                )

                output.write(
                    f"Hybrid Score: "
                    f"{result['hybrid_score']}\n"
                )

                output.write(
                    f"Content: "
                    f"{result['content']}\n"
                )

                output.write(
                    "\n"
                    + "-" * 60
                    + "\n\n"
                )


if __name__ == "__main__":
    unittest.main()