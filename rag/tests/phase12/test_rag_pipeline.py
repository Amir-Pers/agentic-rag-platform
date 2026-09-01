"""
Real end-to-end RAG integration tests.

These tests use the real:

    PDF documents
        ↓
    PostgreSQL + pgvector
        ↓
    BGE-M3 embeddings
        ↓
    retrieval
        ↓
    Qwen3-8B
        ↓
    structured RAG response

Run with:

    python -m unittest rag.tests.phase12.test_rag_pipeline -v

Output:

    rag/tests/phase12/output/rag_test_results.txt
"""

import unittest
from pathlib import Path

from rag.core.rag_pipeline import answer_question


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase12"
    / "output"
)

OUTPUT_FILE = OUTPUT_DIR / "rag_test_results.txt"


class RAGPipelineIntegrationTests(unittest.TestCase):
    """Real end-to-end tests for the complete RAG pipeline."""

    QUESTIONS = [
        {
            "name": "Abbasi cancellation",
            "question": (
                "اگر رزرو هتل عباسی را یک روز قبل از ورود لغو کنم، "
                "چه مقدار از مبلغ رزرو غیرقابل استرداد است؟"
            ),
            "expected_source": "abbasi.pdf",
            "expected_keywords": [
                "۵۰٪",
                "50%",
            ],
        },
        {
            "name": "Burj Al Arab royal suite cancellation",
            "question": (
                "برای سوئیت سلطنتی هتل برج العرب، "
                "آخرین مهلت لغو رزرو بدون جریمه چند روز قبل از ورود است؟"
            ),
            "expected_source": "burj_al_arab.pdf",
            "expected_keywords": [
                "۱۴ روز",
                "14 روز",
                "14",
            ],
        },
    ]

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
                "RAG PIPELINE INTEGRATION TEST RESULTS\n"
            )
            file.write("=" * 100 + "\n\n")

    @classmethod
    def _write_result(
        cls,
        name: str,
        question: str,
        response,
    ) -> None:
        """Append one RAG result to the output file."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write("#" * 100 + "\n")
            file.write(f"TEST: {name}\n")
            file.write("#" * 100 + "\n\n")

            file.write("QUESTION:\n")
            file.write(question)
            file.write("\n\n")

            file.write("ANSWER:\n")
            file.write(response.answer)
            file.write("\n\n")

            file.write(
                f"SOURCES: {len(response.sources)}\n\n"
            )

            for source in response.sources:
                file.write("-" * 100 + "\n")

                file.write(
                    f"Chunk ID: {source.chunk_id}\n"
                )

                file.write(
                    f"Document ID: {source.document_id}\n"
                )

                file.write(
                    f"Chunk Index: {source.chunk_index}\n"
                )

                file.write(
                    f"Source: {source.source}\n"
                )

                file.write(
                    f"Page: {source.page}\n"
                )

                file.write(
                    f"Section: {source.section}\n"
                )

                file.write(
                    f"Content Length: {len(source.content)}\n"
                )

                file.write("\n")
                file.write("Content:\n")
                file.write(source.content)
                file.write("\n")

            file.write("\n\n")

    @staticmethod
    def _normalize_answer(answer: str) -> str:
        """
        Normalize common Persian/Arabic character differences
        and Persian percent signs for keyword matching.
        """

        return (
            answer
            .replace("٪", "%")
            .replace("ي", "ی")
            .replace("ك", "ک")
        )

    def test_real_rag_questions(self):
        """
        Ask two real questions through the complete RAG pipeline.

        The test verifies:

        - The LLM returns a non-empty answer.
        - At least one supporting source is returned.
        - The expected hotel appears in the LLM-selected sources.
        - The answer contains the expected factual information.
        - Returned source chunk IDs are unique.
        - Returned source document IDs are valid.
        - Returned source chunk indexes are valid.
        - Returned source content is non-empty.
        - The output is persisted for manual inspection.
        """

        for case in self.QUESTIONS:
            with self.subTest(
                question=case["question"]
            ):
                response = answer_question(
                    question=case["question"],
                    top_k=5,
                )

                self.assertIsNotNone(response)

                self.assertTrue(
                    response.answer.strip(),
                    "LLM returned an empty answer.",
                )

                self.assertIsInstance(
                    response.sources,
                    list,
                )

                self.assertGreater(
                    len(response.sources),
                    0,
                    "LLM did not return any supporting sources.",
                )

                source_names = {
                    source.source
                    for source in response.sources
                }

                self.assertIn(
                    case["expected_source"],
                    source_names,
                    (
                        "Expected hotel was not present in "
                        "the LLM-selected sources."
                    ),
                )

                chunk_ids = [
                    source.chunk_id
                    for source in response.sources
                ]

                self.assertEqual(
                    len(chunk_ids),
                    len(set(chunk_ids)),
                    "Duplicate source chunk IDs were returned.",
                )

                for source in response.sources:

                    self.assertIsInstance(
                        source.chunk_id,
                        int,
                    )

                    self.assertGreater(
                        source.chunk_id,
                        0,
                    )

                    self.assertIsInstance(
                        source.document_id,
                        int,
                    )

                    self.assertGreater(
                        source.document_id,
                        0,
                    )

                    self.assertIsInstance(
                        source.chunk_index,
                        int,
                    )

                    self.assertGreaterEqual(
                        source.chunk_index,
                        0,
                    )

                    self.assertIsInstance(
                        source.source,
                        str,
                    )

                    self.assertTrue(
                        source.source.strip(),
                    )

                    self.assertIsInstance(
                        source.page,
                        int,
                    )

                    self.assertGreaterEqual(
                        source.page,
                        1,
                    )

                    self.assertTrue(
                        source.content.strip(),
                    )

                answer_normalized = (
                    self._normalize_answer(
                        response.answer
                    )
                )

                keyword_found = any(
                    self._normalize_answer(keyword)
                    in answer_normalized
                    for keyword in case["expected_keywords"]
                )

                self.assertTrue(
                    keyword_found,
                    (
                        "The answer does not contain the "
                        "expected factual information.\n"
                        f"Answer: {response.answer}"
                    ),
                )

                self._write_result(
                    name=case["name"],
                    question=case["question"],
                    response=response,
                )


if __name__ == "__main__":
    unittest.main()