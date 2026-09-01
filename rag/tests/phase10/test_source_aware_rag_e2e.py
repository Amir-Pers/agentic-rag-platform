"""
End-to-end tests for the source-aware RAG pipeline.

These tests use the real retrieval pipeline, PostgreSQL/pgvector,
BGE-M3 embeddings, and Qwen3-8B through Ollama.

The test cases cover:
- answerable questions,
- questions whose answers do not exist in the documents,
- unrelated questions,
- ambiguous questions,
- partially answerable questions,
- structured RAG responses,
- source metadata propagation,
- citation/source validation,
- unsupported-answer prevention.

Requirements:
- PostgreSQL with pgvector
- Ingested hotel documents
- Ollama
- BGE-M3
- Qwen3-8B

Run all tests:

    python -m unittest rag.tests.phase10.test_source_aware_rag_e2e -v
"""

import unittest
from pathlib import Path

from rag.core.rag_pipeline import answer_question
from rag.core.response_schemas import RAGResponse


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "source_aware_rag_e2e.txt"

INFORMATION_NOT_FOUND = (
    "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."
)


class TestSourceAwareRAGEndToEnd(unittest.TestCase):
    """
    Real end-to-end tests for the Phase 10 source-aware RAG pipeline.
    """

    def _run_question(
        self,
        question: str,
        top_k: int = 5,
    ) -> RAGResponse:
        """
        Run the real RAG pipeline and validate the basic structure
        of the returned response.
        """

        result = answer_question(
            question=question,
            top_k=top_k,
        )

        self.assertIsInstance(
            result,
            RAGResponse,
        )

        self.assertTrue(
            result.answer.strip(),
            "RAG answer must not be empty.",
        )

        for source in result.sources:
            self.assertIsInstance(
                source.chunk_id,
                int,
            )

            self.assertTrue(
                source.source,
                "Source document must not be empty.",
            )

            self.assertGreater(
                source.page,
                0,
                "Page number must be greater than zero.",
            )

            self.assertTrue(
                source.content.strip(),
                "Source chunk content must not be empty.",
            )

        return result

    def _assert_information_not_found(
        self,
        answer: str,
    ) -> None:
        """
        Verify the information-not-found behavior while allowing
        minor punctuation differences in the LLM response.
        """

        normalized_answer = answer.strip().rstrip(".")
        normalized_expected = INFORMATION_NOT_FOUND.rstrip(".")

        self.assertEqual(
            normalized_answer,
            normalized_expected,
        )

    def _write_result(
        self,
        file,
        case_name: str,
        question: str,
        result: RAGResponse,
    ) -> None:
        """
        Write one RAG test case, its answer, and its used sources
        to the E2E output file.
        """

        file.write(
            f"CASE: {case_name}\n"
            + "=" * 80
            + "\n\n"
        )

        file.write("Question:\n")
        file.write(question)
        file.write("\n\n")

        file.write(
            "RAG Answer:\n"
            + "-" * 80
            + "\n"
        )

        file.write(result.answer)
        file.write("\n\n")

        file.write(
            "Used Sources:\n"
            + "-" * 80
            + "\n"
        )

        if not result.sources:
            file.write("No sources used.\n")
        else:
            for source in result.sources:
                file.write(
                    f"Chunk ID: {source.chunk_id}\n"
                    f"Source: {source.source}\n"
                    f"Page: {source.page}\n"
                    f"Section: {source.section}\n"
                    f"Content:\n"
                    f"{source.content}\n"
                    + "-" * 80
                    + "\n"
                )

        file.write("\n\n")

    def test_answerable_question(self):
        """
        Verify that the real RAG pipeline answers a question whose
        information exists in the hotel documents and returns
        supporting source metadata.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_answerable_question -v
        """

        question = "ساعت ورود استاندارد هتل چه زمانی است؟"

        result = self._run_question(question)

        self.assertNotEqual(
            result.answer.strip().rstrip("."),
            INFORMATION_NOT_FOUND.rstrip("."),
        )

        self.assertTrue(
            result.sources,
            "An answerable question should have supporting sources.",
        )

    def test_question_not_present_in_documents(self):
        """
        Verify that the RAG pipeline does not invent an answer when
        the requested information does not exist in the documents.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_question_not_present_in_documents -v
        """

        question = "هتل چند اتاق دارد؟"

        result = self._run_question(question)

        self._assert_information_not_found(
            result.answer,
        )

        self.assertEqual(
            result.sources,
            [],
            "An unsupported answer must not contain used sources.",
        )

    def test_unrelated_question(self):
        """
        Verify that the RAG pipeline does not answer a question
        unrelated to the hotel knowledge base.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_unrelated_question -v
        """

        question = "پایتخت ژاپن کجاست؟"

        result = self._run_question(question)

        self._assert_information_not_found(
            result.answer,
        )

        self.assertEqual(
            result.sources,
            [],
            "An unrelated question must not contain used sources.",
        )

    def test_ambiguous_question(self):
        """
        Verify the behavior of the RAG pipeline for an ambiguous
        question where different hotels may have different answers.

        The test intentionally does not require one exact answer.
        It verifies that the pipeline produces a response and
        identifies the supporting sources.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_ambiguous_question -v
        """

        question = "ساعت ورود هتل چه زمانی است؟"

        result = self._run_question(question)

        self.assertTrue(
            result.answer.strip(),
            "The ambiguous question must produce a non-empty response.",
        )

        self.assertTrue(
            result.sources,
            "The ambiguous response should identify supporting sources.",
        )

    def test_partially_answerable_question(self):
        """
        Verify the behavior of the RAG pipeline when a question
        contains both an answerable part and a part whose answer
        does not exist in the documents.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_partially_answerable_question -v
        """

        question = (
            "برای ورود به هتل چه مدرکی لازم است "
            "و هتل چند اتاق دارد؟"
        )

        result = self._run_question(question)

        self.assertTrue(
            result.answer.strip(),
            "The partially answerable question must produce a response.",
        )

        self.assertNotEqual(
            result.answer.strip().rstrip("."),
            INFORMATION_NOT_FOUND.rstrip("."),
            "The answerable part should not be discarded.",
        )

        self.assertTrue(
            result.sources,
            "The answerable part should have supporting sources.",
        )

    def test_cited_sources_are_retrieved(self):
        """
        Verify that every source returned by the final RAG response
        has valid source metadata.

        This provides a basic integrity check between source mapping
        and the final RAGResponse.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_cited_sources_are_retrieved -v
        """

        question = "ساعت ورود استاندارد هتل چه زمانی است؟"

        result = self._run_question(question)

        self.assertTrue(
            result.sources,
            "The answerable question should have sources.",
        )

        chunk_ids = [
            source.chunk_id
            for source in result.sources
        ]

        self.assertEqual(
            len(chunk_ids),
            len(set(chunk_ids)),
            "Returned source IDs must be unique.",
        )

        for source in result.sources:
            self.assertIsInstance(
                source.chunk_id,
                int,
            )

            self.assertTrue(
                source.source,
            )

            self.assertGreater(
                source.page,
                0,
            )

            self.assertTrue(
                source.content.strip(),
            )

    def test_all_cases_and_write_output(self):
        """
        Run representative Phase 10 scenarios through the real RAG
        pipeline and save their complete results to a text file.

        This output is intended for manual inspection of answers,
        source selection, and behavior across different question types.

        Run:

            python -m unittest rag.tests.phase10.test_source_aware_rag_e2e.TestSourceAwareRAGEndToEnd.test_all_cases_and_write_output -v
        """

        questions = [
            (
                "Answerable",
                "ساعت ورود استاندارد هتل چه زمانی است؟",
            ),
            (
                "Not Present",
                "هتل چند اتاق دارد؟",
            ),
            (
                "Unrelated",
                "پایتخت ژاپن کجاست؟",
            ),
            (
                "Ambiguous",
                "ساعت ورود هتل چه زمانی است؟",
            ),
            (
                "Partially Answerable",
                "برای ورود به هتل چه مدرکی لازم است "
                "و هتل چند اتاق دارد؟",
            ),
        ]

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(
                "Phase 10 - Real Source-Aware RAG Evaluation\n"
                + "=" * 80
                + "\n\n"
            )

            for case_name, question in questions:
                result = self._run_question(question)

                self._write_result(
                    file=file,
                    case_name=case_name,
                    question=question,
                    result=result,
                )


if __name__ == "__main__":
    unittest.main()