"""
Phase 10 - End-to-End Ollama Resource Lifecycle Test

This test verifies the complete lifecycle of the shared ChatOllama
instance by creating the client, sending a real request to the local
Qwen3-8B model, validating the response, closing the HTTP clients,
and checking that no ResourceWarning is produced during cleanup.

The test requires Ollama to be running locally with the Qwen3-8B model
available.

Run with:

    python -m unittest rag.tests.phase10.test_llm_resource_lifecycle_e2e -v
"""

from datetime import datetime
from pathlib import Path
import unittest
import warnings

import rag.generation.llm as llm_module


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase10_llm_resource_lifecycle_e2e.txt"


class TestLLMResourceLifecycleE2E(unittest.TestCase):

    def test_real_ollama_request_and_resource_cleanup(self):
        """
        Verify a real Ollama request followed by complete resource cleanup.
        """

        question = "In one short sentence, what is 2 plus 2?"

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        output_lines = [
            "Phase 10 - End-to-End Ollama Resource Lifecycle Test",
            "=" * 60,
            f"Execution time: {datetime.now().isoformat()}",
            "",
            f"Question: {question}",
            "",
        ]

        try:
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

                response = llm.invoke(question)

                self.assertIsNotNone(response)
                self.assertTrue(response.content)

                output_lines.extend(
                    [
                        f"Model: {llm_module.MODEL_NAME}",
                        "",
                        f"Response: {response.content}",
                        "",
                    ]
                )

                llm_module.close_llm()

                resource_warnings = [
                    warning
                    for warning in caught_warnings
                    if issubclass(
                        warning.category,
                        ResourceWarning,
                    )
                ]

            self.assertEqual(
                resource_warnings,
                [],
                "ResourceWarning was raised during Ollama resource cleanup.",
            )

            self.assertIsNone(
                llm_module._llm,
                "Shared LLM instance was not cleared after cleanup.",
            )

            self.assertEqual(
                llm_module._structured_llm_cache,
                {},
                "Structured LLM cache was not cleared after cleanup.",
            )

            output_lines.extend(
                [
                    "ResourceWarning: None",
                    "Shared LLM after cleanup: None",
                    "Structured LLM cache after cleanup: {}",
                    "",
                    "Lifecycle test: PASSED",
                    "=" * 60,
                ]
            )

        finally:
            llm_module.close_llm()

            OUTPUT_FILE.write_text(
                "\n".join(output_lines),
                encoding="utf-8",
            )

        print(
            f"\nLifecycle evaluation output written to: "
            f"{OUTPUT_FILE}"
        )


if __name__ == "__main__":
    unittest.main()