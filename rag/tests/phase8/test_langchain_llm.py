"""
Test the LangChain integration with Qwen3-8B through Ollama.

This test verifies that:
- A ChatOllama instance can be created.
- The configured model is Qwen3-8B.
- LangChain can generate a real response through Ollama.

The generation test uses the real Qwen3-8B model.

Run with:

    python -m unittest rag.tests.phase8.test_langchain_llm -v
"""

import unittest

from rag.generation.llm import get_llm


class TestLangChainLLM(unittest.TestCase):

    def test_creates_qwen_llm(self):
        """Verify that the LangChain LLM is configured correctly."""

        llm = get_llm()

        self.assertEqual(
            llm.model,
            "qwen3:8b",
        )

    def test_generates_response(self):
        """Verify that LangChain can generate a real response."""

        llm = get_llm()

        response = llm.invoke(
            "در یک جمله کوتاه بگو هتل چیست؟"
        )

        self.assertIsNotNone(response)
        self.assertTrue(response.content.strip())


if __name__ == "__main__":
    unittest.main()