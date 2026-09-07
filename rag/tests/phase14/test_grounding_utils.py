"""
Phase 14 tests for grounding utility functions.

This test suite verifies:

1. Removal of the standard refusal sentence.
2. Removal of multiple refusal sentences.
3. Preservation of normal answer content.
4. Whitespace normalization after refusal removal.
5. Empty output when the answer contains only the refusal sentence.
"""

import unittest

from rag.grounding.utils import (
    NOT_FOUND_MESSAGE,
    strip_refusal_sentences,
)


class TestGroundingUtils(unittest.TestCase):

    def test_strip_refusal_from_beginning(self):
        answer = (
            f"{NOT_FOUND_MESSAGE} "
            "ساعت ورود هتل ۱۵:۰۰ است."
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود هتل ۱۵:۰۰ است.",
        )

    def test_strip_refusal_from_end(self):
        answer = (
            "ساعت ورود هتل ۱۵:۰۰ است. "
            f"{NOT_FOUND_MESSAGE}"
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود هتل ۱۵:۰۰ است.",
        )

    def test_strip_refusal_from_middle(self):
        answer = (
            "ساعت ورود هتل ۱۵:۰۰ است. "
            f"{NOT_FOUND_MESSAGE} "
            "ساعت خروج ۱۲:۰۰ است."
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            (
                "ساعت ورود هتل ۱۵:۰۰ است. "
                "ساعت خروج ۱۲:۰۰ است."
            ),
        )

    def test_strip_multiple_refusals(self):
        answer = (
            f"{NOT_FOUND_MESSAGE} "
            "ساعت ورود ۱۵:۰۰ است. "
            f"{NOT_FOUND_MESSAGE}"
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود ۱۵:۰۰ است.",
        )

    def test_strip_refusal_only(self):
        answer = NOT_FOUND_MESSAGE

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "",
        )

    def test_answer_without_refusal_remains_unchanged(self):
        answer = "ساعت ورود هتل ۱۵:۰۰ است."

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            answer,
        )

    def test_strip_refusal_collapses_spaces(self):
        answer = (
            "ساعت ورود هتل ۱۵:۰۰ است.    "
            f"{NOT_FOUND_MESSAGE}"
            "    ساعت خروج ۱۲:۰۰ است."
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            (
                "ساعت ورود هتل ۱۵:۰۰ است. "
                "ساعت خروج ۱۲:۰۰ است."
            ),
        )

    def test_strip_refusal_collapses_multiple_newlines(self):
        answer = (
            "ساعت ورود هتل ۱۵:۰۰ است.\n\n\n\n"
            f"{NOT_FOUND_MESSAGE}"
            "\n\n\n\n"
            "ساعت خروج ۱۲:۰۰ است."
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            (
                "ساعت ورود هتل ۱۵:۰۰ است."
                "\n\n"
                "ساعت خروج ۱۲:۰۰ است."
            ),
        )

    def test_strip_refusal_strips_outer_whitespace(self):
        answer = (
            f"   {NOT_FOUND_MESSAGE}   "
            "ساعت ورود هتل ۱۵:۰۰ است.   "
        )

        result = strip_refusal_sentences(answer)

        self.assertEqual(
            result,
            "ساعت ورود هتل ۱۵:۰۰ است.",
        )


if __name__ == "__main__":
    unittest.main()