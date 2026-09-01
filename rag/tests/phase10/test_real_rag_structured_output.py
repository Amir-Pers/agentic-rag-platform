"""
Integration test for the real structured RAG pipeline.

This test runs the RAG pipeline against the real PostgreSQL
vector store, real BGE-M3 retrieval, and real Qwen3-8B model.

It verifies that:
- the complete retrieval and generation pipeline works,
- Qwen3-8B returns a structured RAGLLMResponse,
- the answer is non-empty,
- used_chunk_ids contains integer chunk IDs,
- cited chunk IDs belong to the retrieved candidate chunks.

The complete test output is also saved to:
    rag/tests/phase10/output/real_rag_structured_output.txt

Requirements:
- PostgreSQL with the project RAG data must be available.
- pgvector must be configured.
- Ollama must be running.
- BGE-M3 must be available.
- Qwen3-8B must be available as qwen3:8b.

Run:
    python -m unittest rag.tests.phase10.test_real_rag_structured_output -v
"""

import unittest
from pathlib import Path

from rag.core.rag_pipeline import answer_question
from rag.core.response_schemas import RAGLLMResponse
from rag.retrieval.semantic_search import retrieve_semantic


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "real_rag_structured_output.txt"


class TestRealRAGStructuredOutput(unittest.TestCase):

    def test_real_rag_returns_structured_response(self):
        question = "ساعت ورود استاندارد هتل چه زمانی است؟"

        retrieved_results = retrieve_semantic(
            query=question,
            top_k=5,
        )

        retrieved_ids = {
            result["id"]
            for result in retrieved_results
        }

        response = answer_question(
            question=question,
            top_k=5,
        )

        self.assertIsInstance(
            response,
            RAGLLMResponse,
        )

        self.assertIsInstance(
            response.answer,
            str,
        )

        self.assertTrue(
            response.answer.strip(),
        )

        self.assertIsInstance(
            response.used_chunk_ids,
            list,
        )

        for chunk_id in response.used_chunk_ids:
            self.assertIsInstance(
                chunk_id,
                int,
            )

            self.assertIn(
                chunk_id,
                retrieved_ids,
            )

        self._write_output(
            question=question,
            retrieved_results=retrieved_results,
            response=response,
        )

    @staticmethod
    def _write_output(
        question: str,
        retrieved_results: list[dict],
        response: RAGLLMResponse,
    ) -> None:
        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write("Real RAG Structured Output\n")
            file.write("=" * 80)
            file.write("\n\n")

            file.write("Question:\n")
            file.write(question)
            file.write("\n\n")

            file.write("Retrieved Chunks:\n")
            file.write("-" * 80)
            file.write("\n")

            for result in retrieved_results:
                file.write(f"ID: {result['id']}\n")
                file.write(f"Source: {result['source']}\n")
                file.write(f"Page: {result['page']}\n")
                file.write(f"Section: {result['section']}\n")
                file.write(f"Distance: {result['distance']}\n")
                file.write("-" * 80)
                file.write("\n")
                file.write(result["content"])
                file.write("\n")
                file.write("=" * 80)
                file.write("\n")

            file.write("\nRAG Answer:\n")
            file.write("-" * 80)
            file.write("\n")
            file.write(response.answer)
            file.write("\n\n")

            file.write("Used Chunk IDs:\n")
            file.write(str(response.used_chunk_ids))
            file.write("\n")


if __name__ == "__main__":
    unittest.main()