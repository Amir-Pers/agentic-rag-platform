"""
Phase 10 - Basic Citation Correctness Tests

These tests verify that LLM-selected chunk IDs are mapped only to chunks
that were actually retrieved, and that source metadata is taken from the
retrieval results rather than being trusted from the LLM.

Run with:

    python -m unittest rag.tests.phase10.test_citation_correctness -v
"""

import unittest

from rag.source_mapping import build_sources


class TestCitationCorrectness(unittest.TestCase):

    def setUp(self):
        self.retrieved_chunks = [
            {
                "id": 17,
                "content": "مدارک مورد نیاز برای اتباع ایرانی کارت ملی است.",
                "source": "checkin_policy.pdf",
                "page": 1,
                "section": None,
                "distance": 0.2,
            },
            {
                "id": 20,
                "content": "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
                "source": "checkin_policy.pdf",
                "page": 2,
                "section": None,
                "distance": 0.3,
            },
            {
                "id": 38,
                "content": "ساعت خروج تا ۱۲:۰۰ ظهر است.",
                "source": "hotel_rules.pdf",
                "page": 2,
                "section": None,
                "distance": 0.4,
            },
        ]

    def test_accepts_retrieved_chunk_id(self):
        """
        Verify that a citation is accepted when its chunk ID exists
        in the retrieved candidate chunks.
        """

        sources = build_sources(
            used_chunk_ids=[20],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0].chunk_id, 20)

    def test_rejects_chunk_id_that_was_not_retrieved(self):
        """
        Verify that the citation mapper rejects a chunk ID that was not
        present in the retrieval result.
        """

        with self.assertRaisesRegex(
            ValueError,
            r"Chunk ID 999 was not retrieved\.",
        ):
            build_sources(
                used_chunk_ids=[999],
                retrieved_chunks=self.retrieved_chunks,
            )

    def test_accepts_multiple_retrieved_chunk_ids(self):
        """
        Verify that multiple valid citations are mapped to their
        corresponding source metadata.
        """

        sources = build_sources(
            used_chunk_ids=[20, 17, 38],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [20, 17, 38],
        )

    def test_preserves_citation_order(self):
        """
        Verify that the order of source metadata follows the order
        of chunk IDs selected by the LLM.
        """

        sources = build_sources(
            used_chunk_ids=[38, 17, 20],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [38, 17, 20],
        )

    def test_removes_duplicate_citations(self):
        """
        Verify that duplicate chunk IDs are removed while preserving
        the first occurrence and the original citation order.
        """

        sources = build_sources(
            used_chunk_ids=[20, 17, 20, 38, 17],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [20, 17, 38],
        )

    def test_unanswerable_response_has_no_sources(self):
        """
        Verify that an unanswerable RAG response can contain no
        citations when the LLM returns an empty used_chunk_ids list.
        """

        sources = build_sources(
            used_chunk_ids=[],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(sources, [])

    def test_source_metadata_comes_from_retrieved_chunk(self):
        """
        Verify that source metadata is copied from the retrieved chunk
        associated with the cited chunk ID.
        """

        sources = build_sources(
            used_chunk_ids=[20],
            retrieved_chunks=self.retrieved_chunks,
        )

        source = sources[0]

        self.assertEqual(source.chunk_id, 20)
        self.assertEqual(source.source, "checkin_policy.pdf")
        self.assertEqual(source.page, 2)
        self.assertIsNone(source.section)
        self.assertEqual(
            source.content,
            "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        )

    def test_unretrieved_chunk_cannot_be_used_with_valid_citations(self):
        """
        Verify that a citation list containing both valid and invalid
        chunk IDs is rejected rather than partially accepted.
        """

        with self.assertRaisesRegex(
            ValueError,
            r"Chunk ID 999 was not retrieved\.",
        ):
            build_sources(
                used_chunk_ids=[20, 999, 17],
                retrieved_chunks=self.retrieved_chunks,
            )


if __name__ == "__main__":
    unittest.main()