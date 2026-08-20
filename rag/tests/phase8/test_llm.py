"""
Test the Qwen3-8B LLM service.

This test verifies that:
- A valid prompt produces a text response.
- Empty prompts are rejected.
- Whitespace-only prompts are rejected.

The valid-prompt test uses the real Qwen3-8B model through Ollama.

Run with:

    python -m unittest rag.tests.phase8.test_llm -v
"""

import unittest

from rag.llm import generate_text


class TestGenerateText(unittest.TestCase):

    def test_rejects_empty_prompt(self):
        """Verify that an empty prompt is rejected."""

        with self.assertRaises(ValueError):
            generate_text("")

    def test_rejects_whitespace_only_prompt(self):
        """Verify that a whitespace-only prompt is rejected."""

        with self.assertRaises(ValueError):
            generate_text("   ")

    def test_generates_text(self):
        """Verify that Qwen3-8B generates a non-empty response."""

        response = generate_text(
            "در یک جمله کوتاه بگو هتل چیست؟"
        )

        self.assertIsInstance(response, str)
        self.assertTrue(response.strip())


if __name__ == "__main__":
    unittest.main()