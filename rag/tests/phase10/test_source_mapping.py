"""
Tests for mapping LLM-selected chunk IDs to source metadata.

These tests verify that:
- selected chunk IDs are mapped to the correct source metadata,
- the order returned by the LLM is preserved,
- duplicate chunk IDs do not produce duplicate sources,
- empty chunk IDs produce an empty source list,
- chunk IDs that were not retrieved are rejected.

Run:
    python -m unittest rag.tests.phase10.test_source_mapping -v
"""

import unittest

from rag.generation.source_mapping import build_sources


RETRIEVED_CHUNKS = [
    {
        "id": 20,
        "content": "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        "source": "checkin_policy.pdf",
        "page": 2,
        "section": None,
        "distance": 0.28,
    },
    {
        "id": 17,
        "content": "پذیرش هتل به صورت ۲۴ ساعته فعال است.",
        "source": "checkin_policy.pdf",
        "page": 1,
        "section": None,
        "distance": 0.30,
    },
    {
        "id": 38,
        "content": "ساعت خروج تا ۱۲:۰۰ ظهر است.",
        "source": "hotel_rules.pdf",
        "page": 2,
        "section": None,
        "distance": 0.31,
    },
]


class TestSourceMapping(unittest.TestCase):

    def test_maps_chunk_ids_to_sources(self):
        used_chunk_ids = [20, 17]

        sources = build_sources(
            used_chunk_ids=used_chunk_ids,
            retrieved_chunks=RETRIEVED_CHUNKS,
        )

        self.assertEqual(len(sources), 2)

        self.assertEqual(sources[0].chunk_id, 20)
        self.assertEqual(
            sources[0].source,
            "checkin_policy.pdf",
        )
        self.assertEqual(sources[0].page, 2)
        self.assertEqual(
            sources[0].content,
            "ساعت ورود استاندارد از ساعت ۱۴:۰۰ است.",
        )

        self.assertEqual(sources[1].chunk_id, 17)

    def test_preserves_model_chunk_order(self):
        used_chunk_ids = [38, 20, 17]

        sources = build_sources(
            used_chunk_ids=used_chunk_ids,
            retrieved_chunks=RETRIEVED_CHUNKS,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [38, 20, 17],
        )

    def test_removes_duplicate_chunk_ids(self):
        used_chunk_ids = [20, 17, 20, 38, 17]

        sources = build_sources(
            used_chunk_ids=used_chunk_ids,
            retrieved_chunks=RETRIEVED_CHUNKS,
        )

        self.assertEqual(
            [source.chunk_id for source in sources],
            [20, 17, 38],
        )

    def test_allows_empty_chunk_ids(self):
        sources = build_sources(
            used_chunk_ids=[],
            retrieved_chunks=RETRIEVED_CHUNKS,
        )

        self.assertEqual(sources, [])

    def test_rejects_chunk_id_not_in_retrieved_results(self):
        with self.assertRaises(ValueError):
            build_sources(
                used_chunk_ids=[20, 999],
                retrieved_chunks=RETRIEVED_CHUNKS,
            )


if __name__ == "__main__":
    unittest.main()