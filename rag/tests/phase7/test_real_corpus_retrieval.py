"""
Test semantic retrieval across the complete hotel document corpus.

This test:
- Loads every PDF from documents/hotels.
- Normalizes and chunks all documents.
- Generates real BGE-M3 embeddings for every chunk.
- Stores all chunks and embeddings in PostgreSQL + pgvector.
- Runs one semantic query for each hotel document.
- Verifies that retrieval returns valid results.
- Writes a compact similarity summary at the top of the output file.
- Writes complete retrieval results below the summary.
- Deletes all test records safely after the test.

Document loading, normalization, chunking, embedding generation,
and vector storage are already tested in previous phases. They are
used here as prerequisites for testing semantic retrieval across
the complete document corpus.

The test requires:
- Ollama running with BGE-M3.
- PostgreSQL running with pgvector.

Run with:

    python -m unittest rag.tests.phase7.test_real_corpus_retrieval -v
"""

import unittest
from pathlib import Path

from rag.ingestion.chunking import split_documents
from rag.retrieval.embedding import embed_text
from rag.ingestion.pdf_loader import (
    load_pdf,
)
from rag.core.normalization import normalize_documents

from rag.retrieval.semantic_search import retrieve_semantic 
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
OUTPUT_FILE = OUTPUT_DIR / "real_corpus_retrieval_results.txt"


QUERIES = {
    "cancellation_policy.pdf": (
        "اگر بخواهم رزرو هتل را لغو کنم، "
        "شرایط و مهلت آن چیست؟"
    ),
    "hotel_rules.pdf": (
        "مهمانان هنگام اقامت در هتل باید "
        "چه قوانین و مقرراتی را رعایت کنند؟"
    ),
    "checkin_policy.pdf": (
        "ساعت ورود به هتل چه زمانی است و "
        "برای پذیرش هنگام ورود چه شرایطی وجود دارد؟"
    ),
    "breakfast_policy.pdf": (
        "صبحانه هتل چه زمانی و با چه شرایطی "
        "برای مهمانان ارائه می‌شود؟"
    ),
    "faq.pdf": (
        "مهمانان معمولاً درباره رزرو و اقامت "
        "در هتل چه سؤالاتی دارند؟"
    ),
}


class RealCorpusRetrievalTests(unittest.TestCase):
    """Test semantic retrieval across all hotel documents."""

    def test_real_corpus_semantic_retrieval(self):
        """Verify retrieval across the complete hotel PDF corpus."""

        pdf_paths = sorted(DOCUMENTS_DIR.glob("*.pdf"))

        self.assertEqual(
            len(pdf_paths),
            len(QUERIES),
        )

        stored_ids = []

        try:
            all_chunks = []

            # Process every hotel PDF.
            for pdf_path in pdf_paths:
                documents = load_pdf(pdf_path)
                documents = normalize_documents(documents)
                chunks = split_documents(documents)

                self.assertGreater(
                    len(chunks),
                    0,
                    msg=f"No chunks created for {pdf_path.name}",
                )

                all_chunks.extend(chunks)

            self.assertGreater(len(all_chunks), 0)

            # Generate embeddings and store every chunk.
            for chunk in all_chunks:
                embedding = embed_text(chunk.page_content)

                self.assertIsInstance(
                    embedding,
                    list,
                )

                self.assertEqual(
                    len(embedding),
                    1024,
                )

                document_id = store_chunk(
                    chunk=chunk,
                    embedding=embedding,
                )

                self.assertIsInstance(
                    document_id,
                    int,
                )

                self.assertGreater(
                    document_id,
                    0,
                )

                stored_ids.append(document_id)

            retrieval_results = []

            # Run one query for each document.
            for source, query in QUERIES.items():
                results = retrieve_semantic(
                    query,
                    top_k=5,
                )

                self.assertGreater(
                    len(results),
                    0,
                    msg=f"No results returned for {source}",
                )

                self.assertLessEqual(
                    len(results),
                    5,
                )

                distances = [
                    result["distance"]
                    for result in results
                ]

                self.assertEqual(
                    distances,
                    sorted(distances),
                    msg=f"Results are not ordered for {source}",
                )

                for result in results:
                    self.assertIn("id", result)
                    self.assertIn("content", result)
                    self.assertIn("source", result)
                    self.assertIn("page", result)
                    self.assertIn("section", result)
                    self.assertIn("distance", result)

                    self.assertIsInstance(
                        result["id"],
                        int,
                    )

                    self.assertIsInstance(
                        result["content"],
                        str,
                    )

                    self.assertIsInstance(
                        result["source"],
                        str,
                    )

                    self.assertIsInstance(
                        result["page"],
                        int,
                    )

                    self.assertIsNotNone(
                        result["distance"],
                    )

                retrieval_results.append(
                    {
                        "source": source,
                        "query": query,
                        "results": results,
                    }
                )

            self._write_results(
                total_chunks=len(all_chunks),
                retrieval_results=retrieval_results,
            )

        finally:
            # Always clean up every test record.
            for document_id in stored_ids:
                delete_chunk(document_id)

    @staticmethod
    def _write_results(
        total_chunks: int,
        retrieval_results: list[dict],
    ) -> None:
        """Write compact similarity summary and full results."""

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        with OUTPUT_FILE.open(
            "w",
            encoding="utf-8",
        ) as file:

            # =========================================================
            # Compact similarity summary
            # =========================================================

            file.write("Semantic Retrieval Similarity Summary\n")
            file.write("=" * 80)
            file.write("\n\n")

            file.write(
                f"Total chunks: {total_chunks}\n"
            )

            file.write(
                f"Total queries: {len(retrieval_results)}\n\n"
            )

            for item in retrieval_results:
                source = item["source"]
                query = item["query"]
                results = item["results"]

                file.write(
                    f"Document: {source}\n"
                )

                file.write(
                    f"Query: {query}\n"
                )

                file.write(
                    "Top-5 similarity: "
                )

                similarities = []

                for result in results:
                    similarity = (
                        1 - result["distance"]
                    ) * 100

                    similarities.append(
                        f"{similarity:.2f}%"
                    )

                file.write(
                    " | ".join(similarities)
                )

                file.write("\n\n")

            # =========================================================
            # Full retrieval results
            # =========================================================

            file.write("\n")
            file.write("=" * 80)
            file.write("\n")
            file.write("Complete Retrieval Results\n")
            file.write("=" * 80)
            file.write("\n\n")

            for query_number, item in enumerate(
                retrieval_results,
                start=1,
            ):
                file.write(
                    f"QUERY {query_number}\n"
                )

                file.write(
                    "-" * 80
                )

                file.write("\n")

                file.write(
                    f"Target document: {item['source']}\n"
                )

                file.write(
                    f"Query: {item['query']}\n"
                )

                file.write(
                    f"Number of results: "
                    f"{len(item['results'])}\n\n"
                )

                for rank, result in enumerate(
                    item["results"],
                    start=1,
                ):
                    similarity = (
                        1 - result["distance"]
                    ) * 100

                    file.write(
                        "=" * 80
                    )

                    file.write("\n")

                    file.write(
                        f"Rank: {rank}\n"
                    )

                    file.write(
                        f"ID: {result['id']}\n"
                    )

                    file.write(
                        f"Distance: "
                        f"{result['distance']}\n"
                    )

                    file.write(
                        f"Similarity: "
                        f"{similarity:.2f}%\n"
                    )

                    file.write(
                        f"Source: "
                        f"{result['source']}\n"
                    )

                    file.write(
                        f"Page: "
                        f"{result['page']}\n"
                    )

                    file.write(
                        f"Section: "
                        f"{result['section']}\n"
                    )

                    file.write(
                        "\nContent:\n"
                    )

                    file.write(
                        result["content"]
                    )

                    file.write("\n\n")


if __name__ == "__main__":
    unittest.main()