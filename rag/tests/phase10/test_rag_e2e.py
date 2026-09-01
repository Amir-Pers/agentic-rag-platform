"""
Phase 10 - End-to-End RAG Evaluation

This test verifies the complete RAG pipeline using one answerable question
and one question whose answer is not present in the documents. It checks
that answerable questions return sources and that unanswerable questions
do not return any sources.

The test prints the RAG results to the console and writes the same results
to a text file under the project's output directory.

Run with:

    python -m unittest rag.tests.phase10.test_rag_e2e -v
"""

from datetime import datetime
from pathlib import Path
import unittest

from rag.generation.llm import close_llm
from rag.core.rag_pipeline import answer_question


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase10_rag_e2e.txt"


class TestRAGE2E(unittest.TestCase):

    def test_answerable_and_unanswerable_questions(self):
        """
        Verify RAG behavior for an answerable and an unanswerable question.
        """

        questions = [
            (
                "ساعت ورود استاندارد هتل چه زمانی است؟",
                True,
            ),
            (
                "هتل چند اتاق دارد؟",
                False,
            ),
        ]

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        output_lines = [
            "Phase 10 - End-to-End RAG Evaluation",
            "=" * 60,
            f"Execution time: {datetime.now().isoformat()}",
            "",
        ]

        try:
            for index, (question, should_have_sources) in enumerate(
                questions,
                start=1,
            ):
                response = answer_question(
                    question=question,
                    top_k=5,
                )

                self.assertTrue(response.answer)

                if should_have_sources:
                    self.assertTrue(
                        response.sources,
                        f"Expected sources for question: {question}",
                    )
                else:
                    self.assertEqual(
                        response.sources,
                        [],
                        f"Expected no sources for question: {question}",
                    )

                result_lines = [
                    f"Question {index}",
                    "-" * 60,
                    f"Question: {question}",
                    "",
                    f"Answer: {response.answer}",
                    "",
                    "Sources:",
                ]

                if response.sources:
                    for source in response.sources:
                        result_lines.extend(
                            [
                                f"  Chunk ID: {source.chunk_id}",
                                f"  Source: {source.source}",
                                f"  Page: {source.page}",
                                f"  Section: {source.section}",
                                f"  Content: {source.content}",
                                "",
                            ]
                        )
                else:
                    result_lines.append("  No sources used.")

                result_lines.extend(
                    [
                        "=" * 60,
                        "",
                    ]
                )

                output_lines.extend(result_lines)

                print("\n".join(result_lines))

        finally:
            close_llm()

        OUTPUT_FILE.write_text(
            "\n".join(output_lines),
            encoding="utf-8",
        )

        print(f"\nEvaluation output written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    unittest.main()