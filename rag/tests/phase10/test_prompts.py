"""
Tests for source-aware RAG context and prompt construction.

These tests verify that:
- retrieved chunks are formatted with their metadata,
- chunk IDs, sources, pages, sections, and content are preserved,
- empty retrieval results are rejected,
- source attribution instructions are included in the RAG prompt.

Run:
    python -m unittest rag.tests.phase10.test_prompts -v
"""

import unittest

from rag.generation.prompts import build_rag_context
from rag.generation.prompts import build_rag_prompt

class TestBuildRAGContext(unittest.TestCase):

    def test_builds_source_aware_context(self):
        results = [
            {
                "id": 17,
                "content": "متن مربوط به قوانین هتل",
                "source": "hotel_rules.pdf",
                "page": 2,
                "section": None,
                "distance": 0.18,
            },
            {
                "id": 20,
                "content": "متن مربوط به پذیرش",
                "source": "checkin_policy.pdf",
                "page": 1,
                "section": "Check-in",
                "distance": 0.22,
            },
        ]

        context = build_rag_context(results)

        self.assertIn("[CHUNK_ID: 17]", context)
        self.assertIn("Source: hotel_rules.pdf", context)
        self.assertIn("Page: 2", context)
        self.assertIn("Section: None", context)
        self.assertIn("متن مربوط به قوانین هتل", context)

        self.assertIn("[CHUNK_ID: 20]", context)
        self.assertIn("Source: checkin_policy.pdf", context)
        self.assertIn("Page: 1", context)
        self.assertIn("Section: Check-in", context)
        self.assertIn("متن مربوط به پذیرش", context)

    def test_rejects_empty_results(self):
        with self.assertRaises(ValueError):
            build_rag_context([])

    def test_prompt_contains_source_attribution_instructions(self):
        context = """[CHUNK_ID: 17]
Source: hotel_rules.pdf
Page: 2
Section: None

متن تست"""

        prompt = build_rag_prompt(
            context=context,
            question="سؤال تست",
        )

        self.assertIn("[CHUNK_ID: 17]", prompt)
        self.assertIn("used_chunk_ids", prompt)
        self.assertIn("hotel_rules.pdf", prompt)
        self.assertIn("Page: 2", prompt)
        self.assertIn("سؤال تست", prompt)


if __name__ == "__main__":
    unittest.main()