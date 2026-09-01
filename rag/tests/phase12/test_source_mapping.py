"""
Unit tests for RAG source mapping.

Run with:

    python -m unittest rag.tests.phase12.test_source_mapping -v
"""

import unittest

from rag.generation.source_mapping import build_sources


class SourceMappingTests(unittest.TestCase):
    """Test mapping LLM-selected chunk IDs to RAG sources."""

    def setUp(self):
        self.retrieved_chunks = [
            {
                "id": 8,
                "document_id": 2,
                "chunk_index": 1,
                "content": "محتوای chunk شماره ۸",
                "source": "burj_al_arab.pdf",
                "page": 1,
                "section": "شرایط لغو رزرو",
                "distance": 0.1,
            },
            {
                "id": 12,
                "document_id": 2,
                "chunk_index": 5,
                "content": "محتوای chunk شماره ۱۲",
                "source": "burj_al_arab.pdf",
                "page": 2,
                "section": "ضوابط صبحانه",
                "distance": 0.2,
            },
            {
                "id": 21,
                "document_id": 4,
                "chunk_index": 2,
                "content": "محتوای chunk شماره ۲۱",
                "source": "dariush.pdf",
                "page": 1,
                "section": "شرایط ورود",
                "distance": 0.3,
            },
        ]

    def test_build_sources_maps_all_metadata(self):
        """Selected chunk metadata must be mapped correctly."""

        sources = build_sources(
            used_chunk_ids=[8],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(len(sources), 1)

        source = sources[0]

        self.assertEqual(source.chunk_id, 8)
        self.assertEqual(source.document_id, 2)
        self.assertEqual(source.chunk_index, 1)

        self.assertEqual(
            source.source,
            "burj_al_arab.pdf",
        )

        self.assertEqual(source.page, 1)

        self.assertEqual(
            source.section,
            "شرایط لغو رزرو",
        )

        self.assertEqual(
            source.content,
            "محتوای chunk شماره ۸",
        )

    def test_build_sources_preserves_llm_order(self):
        """Sources must follow the order selected by the LLM."""

        sources = build_sources(
            used_chunk_ids=[21, 8, 12],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [21, 8, 12],
        )

    def test_build_sources_removes_duplicate_chunk_ids(self):
        """Duplicate selected chunk IDs must appear only once."""

        sources = build_sources(
            used_chunk_ids=[8, 8, 12, 8],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [8, 12],
        )

        self.assertEqual(len(sources), 2)

    def test_build_sources_raises_for_unknown_chunk(self):
        """An unknown chunk ID must raise ValueError."""

        with self.assertRaises(ValueError):
            build_sources(
                used_chunk_ids=[999],
                retrieved_chunks=self.retrieved_chunks,
            )

    def test_build_sources_returns_empty_for_no_used_chunks(self):
        """No selected chunks must produce an empty source list."""

        sources = build_sources(
            used_chunk_ids=[],
            retrieved_chunks=self.retrieved_chunks,
        )

        self.assertEqual(sources, [])


if __name__ == "__main__":
    unittest.main()