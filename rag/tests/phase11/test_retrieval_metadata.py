"""
Phase 11 - Retrieval Metadata Test

Verify that section metadata stored in PostgreSQL survives retrieval.

This test uses the real vector store and embedding pipeline.
No mocking is used.

Run with:

    python -m unittest rag.tests.phase11.test_retrieval_metadata -v
"""

import unittest

from rag.retrieval.semantic_search import retrieve_semantic


class TestPhase11RetrievalMetadata(unittest.TestCase):
    """Test metadata preservation during semantic retrieval."""

    def test_retrieved_chunks_contain_required_metadata(self):
        """
        Every retrieved chunk must contain source, page, and section
        metadata.
        """

        results = retrieve_semantic(
            query="شرایط لغو رزرو هتل عباسی",
            top_k=5,
        )

        self.assertGreater(
            len(results),
            0,
            "Retrieval returned no results.",
        )

        required_metadata = {
            "source",
            "page",
            "section",
        }

        for result in results:
            self.assertTrue(
                required_metadata.issubset(result.keys()),
                (
                    "Retrieved result is missing required metadata: "
                    f"{required_metadata - set(result.keys())}"
                ),
            )

    def test_section_metadata_is_retrieved(self):
        """
        At least one retrieved chunk should contain a non-empty section.
        """

        results = retrieve_semantic(
            query="شرایط لغو رزرو هتل عباسی",
            top_k=5,
        )

        sections = [
            result.get("section")
            for result in results
            if result.get("section")
        ]

        self.assertTrue(
            sections,
            "No retrieved chunk contained section metadata.",
        )

    def test_abbasi_cancellation_section_is_retrieved(self):
        """
        A query about Abbasi hotel's cancellation policy should retrieve
        at least one chunk from the cancellation section.
        """

        results = retrieve_semantic(
            query="شرایط لغو رزرو هتل عباسی",
            top_k=5,
        )

        matching_results = [
            result
            for result in results
            if (
                result.get("source") == "abbasi.pdf"
                and result.get("section") == "شرایط لغو رزرو"
            )
        ]

        self.assertTrue(
            matching_results,
            (
                "Expected to retrieve a chunk from the Abbasi cancellation "
                "section."
            ),
        )

    def test_rag_context_contains_section_metadata(self):
        """
        Retrieved section metadata must be included in the RAG context.
        """

        results = retrieve_semantic(
            query="شرایط لغو رزرو هتل عباسی",
            top_k=5,
        )

        from rag.generation.prompts import build_rag_context

        context = build_rag_context(results)

        self.assertIn(
            "Section:",
            context,
        )

        self.assertIn(
            "شرایط لغو رزرو",
            context,
        )

    def test_rag_context_contains_source_and_page_metadata(self):
        """
        RAG context must preserve source and page metadata from retrieval.
        """

        results = retrieve_semantic(
            query="شرایط لغو رزرو هتل عباسی",
            top_k=5,
        )

        from rag.generation.prompts import build_rag_context

        context = build_rag_context(results)

        self.assertIn(
            "Source:",
            context,
        )

        self.assertIn(
            "Page:",
            context,
        )

        self.assertIn(
            "abbasi.pdf",
            context,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)