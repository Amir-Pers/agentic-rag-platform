"""
Phase 10 - Ollama LLM Resource Lifecycle Test

This test verifies that the shared ChatOllama instance and its internal
HTTP clients are created and properly released without leaving unclosed
resources behind.

The test also verifies that the shared LLM state and structured-output
cache are cleared after cleanup.

Run with:

    python -m unittest rag.tests.phase10.test_llm_resource_lifecycle -v
"""

import warnings
import unittest

import rag.generation.llm as llm_module


class TestLLMResourceLifecycle(unittest.TestCase):

    def tearDown(self):
        """
        Ensure the shared LLM client is closed even if the test fails.
        """

        llm_module.close_llm()

    def test_llm_resources_are_closed(self):
        """
        Verify that ChatOllama HTTP resources are closed without warnings.
        """

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ResourceWarning)

            llm = llm_module.get_llm()

            self.assertIsNotNone(llm)
            self.assertIsNotNone(
                getattr(llm, "_client", None),
            )
            self.assertIsNotNone(
                getattr(llm, "_async_client", None),
            )

            llm_module.close_llm()

            resource_warnings = [
                warning
                for warning in caught_warnings
                if issubclass(warning.category, ResourceWarning)
            ]

        self.assertEqual(
            resource_warnings,
            [],
            "ResourceWarning was raised while closing the Ollama clients.",
        )

        self.assertIsNone(
            llm_module._llm,
            "Shared LLM instance was not cleared after close.",
        )

        self.assertEqual(
            llm_module._structured_llm_cache,
            {},
            "Structured LLM cache was not cleared after close.",
        )


if __name__ == "__main__":
    unittest.main()