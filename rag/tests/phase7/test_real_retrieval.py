"""
Test the complete real semantic retrieval pipeline.

This test:
- Uses a real hotel PDF and the existing document processing pipeline.
- Generates real BGE-M3 embeddings for document chunks.
- Stores the chunks and embeddings in PostgreSQL + pgvector.
- Executes both a simple and a semantically harder retrieval query.
- Verifies the returned results, metadata, and distance values.
- Writes retrieved results to a text file for manual inspection.
- Deletes all test records safely.

Document loading, normalization, and chunking are already tested
in previous phases and are only used here as prerequisites for
the retrieval pipeline.

The test requires:
- Ollama running with BGE-M3.
- PostgreSQL running with pgvector.

Run with:

    python -m unittest rag.tests.phase7.test_real_retrieval -v
"""

import unittest
from pathlib import Path

from rag.ingestion.chunking import split_documents
from rag.retrieval.embedding import embed_text
from rag.ingestion.pdf_loader import (
    load_pdf,
)
from rag.core.normalization import normalize_documents
from rag.retrieval import retrieve
from rag.storage.vector_store import (
    delete_chunk,
    store_chunk,
)


DOCUMENTS_DIR = (
    Path(__file__).resolve().parents[3]
    / "documents"
    / "hotels"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "retrieval_results.txt"


class RealRetrievalTests(unittest.TestCase):
    """Test semantic retrieval with a real hotel document."""

    def test_real_semantic_retrieval(self):
        """Verify retrieval using real BGE-M3 embeddings and pgvector."""

        pdf_path = DOCUMENTS_DIR / "cancellation_policy.pdf"

        documents = load_pdf(pdf_path)
        documents = normalize_documents(documents)
        chunks = split_documents(documents)

        stored_ids = []

        try:
            # Generate embeddings and store all chunks.
            for chunk in chunks:
                embedding = embed_text(chunk.page_content)

                self.assertIsInstance(embedding, list)
                self.assertEqual(len(embedding), 1024)

                document_id = store_chunk(
                    chunk=chunk,
                    embedding=embedding,
                )

                self.assertIsInstance(document_id, int)
                self.assertGreater(document_id, 0)

                stored_ids.append(document_id)

            queries = [
                "شرایط لغو رزرو چیست؟",
                (
                    "اگر مهمان بخواهد رزرو خود را لغو کند، "
                    "چه زمانی می‌تواند بدون پرداخت جریمه این کار را انجام دهد؟"
                ),
            ]

            all_results = []

            for query in queries:
                results = retrieve(
                    query,
                    top_k=5,
                )

                # Verify that retrieval returned results.
                self.assertGreater(len(results), 0)
                self.assertLessEqual(len(results), 5)

                # Verify the structure of each retrieved result.
                for result in results:
                    self.assertIn("id", result)
                    self.assertIn("content", result)
                    self.assertIn("source", result)
                    self.assertIn("page", result)
                    self.assertIn("section", result)
                    self.assertIn("distance", result)

                    self.assertIsInstance(result["id"], int)
                    self.assertIsInstance(result["content"], str)

                    self.assertEqual(
                        result["source"],
                        "cancellation_policy.pdf",
                    )

                    self.assertIsInstance(result["page"], int)
                    self.assertIsNotNone(result["distance"])

                # Verify that results are ordered by cosine distance.
                distances = [result["distance"] for result in results]

                self.assertEqual(
                    distances,
                    sorted(distances),
                )

                all_results.append(
                    {
                        "query": query,
                        "results": results,
                    }
                )

            # Write all retrieval results for manual inspection.
            self._write_results(all_results)

        finally:
            # Always clean up all test records.
            for document_id in stored_ids:
                delete_chunk(document_id)

    @staticmethod
    def _write_results(
        all_results: list[dict],
    ) -> None:
        """Write retrieved results to a text file for inspection."""

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write("Semantic Retrieval Results\n")
            file.write("=" * 80)
            file.write("\n\n")

            for query_number, query_data in enumerate(
                all_results,
                start=1,
            ):
                query = query_data["query"]
                results = query_data["results"]

                file.write(f"Query {query_number}\n")
                file.write("-" * 80)
                file.write("\n")

                file.write("Query:\n")
                file.write(query)
                file.write("\n\n")

                file.write("Number of results: ")
                file.write(str(len(results)))
                file.write("\n\n")

                for rank, result in enumerate(results, start=1):
                    file.write("=" * 80)
                    file.write("\n")

                    file.write(f"Rank: {rank}\n")
                    file.write(f"ID: {result['id']}\n")
                    file.write(f"Distance: {result['distance']}\n")
                    file.write(f"Source: {result['source']}\n")
                    file.write(f"Page: {result['page']}\n")
                    file.write(f"Section: {result['section']}\n")

                    file.write("\nContent:\n")
                    file.write(result["content"])
                    file.write("\n\n")

                file.write("\n\n")


if __name__ == "__main__":
    unittest.main()