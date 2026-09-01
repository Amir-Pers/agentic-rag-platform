"""
Real RAG resource lifecycle integration tests.

These tests execute the complete RAG pipeline with the real Qwen3-8B
model through Ollama.

The tests verify that:
- real RAG questions can be answered successfully;
- structured responses are generated correctly;
- source metadata is returned;
- an unanswerable question does not produce an invented answer;
- the shared LLM resource can be explicitly closed;
- running the real RAG pipeline does not leave ResourceWarning objects.

Run with:

    python -W error::ResourceWarning -m unittest rag.tests.phase10.test_rag_resource -v

Requirements:
- Ollama must be running.
- qwen3:8b must be available locally.
- PostgreSQL/pgvector must be running.
- The project's RAG database must contain the ingested documents.
"""

from pathlib import Path
import unittest

from rag.generation.llm import close_llm
from rag.core.rag_pipeline import answer_question


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "real_rag_resource_output.txt"

INFORMATION_NOT_FOUND = (
    "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست"
)


class TestRAGResourceLifecycle(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        """
        Explicitly close the shared LLM after every test.

        This ensures that the HTTP client used by ChatOllama is closed
        after each real RAG invocation and does not leave open sockets.
        """
        close_llm()

    def _write_result(
        self,
        question: str,
        result,
    ) -> None:
        """
        Append a real RAG result to the integration-test output file.
        """
        with OUTPUT_FILE.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write("=" * 80 + "\n")
            file.write("REAL RAG RESOURCE LIFECYCLE TEST\n")
            file.write("=" * 80 + "\n\n")

            file.write("Question:\n")
            file.write(f"{question}\n\n")

            file.write("Answer:\n")
            file.write("-" * 80 + "\n")
            file.write(f"{result.answer}\n\n")

            file.write("Used Sources:\n")
            file.write("-" * 80 + "\n")

            if not result.sources:
                file.write("No sources used.\n")
            else:
                for source in result.sources:
                    file.write(
                        f"Chunk ID: {source.chunk_id}\n"
                        f"Source: {source.source}\n"
                        f"Page: {source.page}\n"
                        f"Section: {source.section}\n"
                        f"Content:\n{source.content}\n"
                    )
                    file.write("-" * 80 + "\n")

            file.write("\n")

    def test_real_rag_breakfast_question_has_sources(self):
        """
        Verify that a new answerable question about breakfast is handled
        by the complete real RAG pipeline and returns source metadata.
        """
        question = (
            "در هتل پارسیان آزادی، آیا امکان سرو صبحانه در اتاق وجود دارد؟"
        )

        result = answer_question(
            question=question,
            top_k=5,
        )

        self._write_result(question, result)

        self.assertTrue(result.answer.strip())

        self.assertNotEqual(
            result.answer.strip().rstrip("."),
            INFORMATION_NOT_FOUND,
        )

        self.assertTrue(result.sources)

        self.assertTrue(
            any(
                source.source == "breakfast_policy.pdf"
                for source in result.sources
            )
        )

    def test_real_rag_hotel_rules_question_has_sources(self):
        """
        Verify that a new question about hotel rules is answered by the
        complete real RAG pipeline and returns supporting source metadata.
        """
        question = (
            "در هتل قصر طلایی، ساعت سکوت عمومی چه بازه‌ای است؟"
        )

        result = answer_question(
            question=question,
            top_k=5,
        )

        self._write_result(question, result)

        self.assertTrue(result.answer.strip())

        self.assertNotEqual(
            result.answer.strip().rstrip("."),
            INFORMATION_NOT_FOUND,
        )

        self.assertTrue(result.sources)

        self.assertTrue(
            any(
                source.source == "hotel_rules.pdf"
                for source in result.sources
            )
        )

    def test_real_rag_unanswerable_question_does_not_invent_answer(self):
        """
        Verify that a new question whose answer is not available in the
        documents does not cause the real RAG pipeline to invent an answer.
        """
        question = "آیا هتل‌ها پارکینگ رایگان دارند؟"

        result = answer_question(
            question=question,
            top_k=5,
        )

        self._write_result(question, result)

        self.assertEqual(
            result.answer.strip().rstrip("."),
            INFORMATION_NOT_FOUND,
        )

        self.assertEqual(
            result.sources,
            [],
        )


if __name__ == "__main__":
    unittest.main()