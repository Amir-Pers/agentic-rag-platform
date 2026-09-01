"""
Test the initial RAG prompt construction.

This test verifies that:
- A prompt is built from context and question.
- The context is included in the prompt.
- The question is included in the prompt.
- Empty context is rejected.
- Whitespace-only context is rejected.
- Empty questions are rejected.
- Whitespace-only questions are rejected.

Run with:

    python -m unittest rag.tests.phase8.test_prompts -v
"""

import unittest

from rag.generation.prompts import build_rag_prompt


class TestBuildRagPrompt(unittest.TestCase):

    def test_builds_prompt_with_context_and_question(self):
        """Verify that context and question are included."""

        context = (
            "هتل اسپیناس پالاس: "
            "لغو رایگان تا ۸۴ ساعت قبل از تاریخ ورود امکانپذیر است."
        )

        question = "شرایط لغو رزرو چیست؟"

        prompt = build_rag_prompt(
            context=context,
            question=question,
        )

        self.assertIn(context, prompt)
        self.assertIn(question, prompt)
        self.assertIn("CONTEXT:", prompt)
        self.assertIn("QUESTION:", prompt)
        self.assertIn("ANSWER:", prompt)

    def test_rejects_empty_context(self):
        """Verify that empty context is rejected."""

        with self.assertRaises(ValueError):
            build_rag_prompt(
                context="",
                question="شرایط لغو رزرو چیست؟",
            )

    def test_rejects_whitespace_only_context(self):
        """Verify that whitespace-only context is rejected."""

        with self.assertRaises(ValueError):
            build_rag_prompt(
                context="   ",
                question="شرایط لغو رزرو چیست؟",
            )

    def test_rejects_empty_question(self):
        """Verify that an empty question is rejected."""

        with self.assertRaises(ValueError):
            build_rag_prompt(
                context="هتل دارای پذیرش ۲۴ ساعته است.",
                question="",
            )

    def test_rejects_whitespace_only_question(self):
        """Verify that a whitespace-only question is rejected."""

        with self.assertRaises(ValueError):
            build_rag_prompt(
                context="هتل دارای پذیرش ۲۴ ساعته است.",
                question="   ",
            )


if __name__ == "__main__":
    unittest.main()