"""
Phase 11 - Source Mapping Metadata

Verify that chunk metadata retrieved from the vector store is correctly
mapped into RAGSource objects.

This test is intentionally deterministic and does not depend on the
embedding model, vector similarity, or LLM behavior.

Run with:

    python -m unittest rag.tests.phase11.test_source_mapping_metadata -v
"""

import unittest

from rag.generation.source_mapping import build_sources


class TestPhase11SourceMappingMetadata(unittest.TestCase):

    def test_section_metadata_is_mapped_to_rag_source(self):
        """
        Section metadata from a retrieved chunk must be preserved
        in the final RAGSource.
        """

        retrieved_chunks = [
            {
                "id": 10,
                "content": "لغو رایگان تا ۷۲ ساعت قبل از ورود.",
                "source": "abbasi.pdf",
                "page": 1,
                "section": "شرایط لغو رزرو",
                "distance": 0.1,
            }
        ]

        sources = build_sources(
            used_chunk_ids=[10],
            retrieved_chunks=retrieved_chunks,
        )

        self.assertEqual(len(sources), 1)

        source = sources[0]

        self.assertEqual(source.chunk_id, 10)
        self.assertEqual(source.source, "abbasi.pdf")
        self.assertEqual(source.page, 1)
        self.assertEqual(source.section, "شرایط لغو رزرو")
        self.assertEqual(
            source.content,
            "لغو رایگان تا ۷۲ ساعت قبل از ورود.",
        )

    def test_none_section_is_preserved(self):
        """
        A chunk without a reliable section must preserve section=None.
        """

        retrieved_chunks = [
            {
                "id": 20,
                "content": "Hotel Booking Knowledge Base",
                "source": "abbasi.pdf",
                "page": 1,
                "section": None,
                "distance": 0.2,
            }
        ]

        sources = build_sources(
            used_chunk_ids=[20],
            retrieved_chunks=retrieved_chunks,
        )

        self.assertEqual(len(sources), 1)
        self.assertIsNone(sources[0].section)

    def test_multiple_sources_preserve_metadata(self):
        """
        Metadata from multiple retrieved chunks must remain associated
        with the correct chunk.
        """

        retrieved_chunks = [
            {
                "id": 10,
                "content": "Cancellation policy",
                "source": "abbasi.pdf",
                "page": 1,
                "section": "شرایط لغو رزرو",
                "distance": 0.1,
            },
            {
                "id": 20,
                "content": "Check-in policy",
                "source": "burj_al_arab.pdf",
                "page": 1,
                "section": "ضوابط ورود و خروج",
                "distance": 0.2,
            },
        ]

        sources = build_sources(
            used_chunk_ids=[10, 20],
            retrieved_chunks=retrieved_chunks,
        )

        self.assertEqual(len(sources), 2)

        self.assertEqual(
            sources[0].section,
            "شرایط لغو رزرو",
        )

        self.assertEqual(
            sources[1].section,
            "ضوابط ورود و خروج",
        )

        self.assertEqual(
            sources[0].source,
            "abbasi.pdf",
        )

        self.assertEqual(
            sources[1].source,
            "burj_al_arab.pdf",
        )


if __name__ == "__main__":
    unittest.main()