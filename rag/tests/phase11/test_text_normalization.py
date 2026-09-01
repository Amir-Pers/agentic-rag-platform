"""
Phase 12 - Text Normalization Unit Test

This test verifies the text normalization layer independently from PDF
loading. It focuses on Unicode normalization, Arabic-to-Persian character
normalization, RTL/LTR digit handling, time values, percentages, plain
numbers, English text, and mixed Persian/English content.

The test does not require Ollama, PostgreSQL, embeddings, or any external
service.

Run with:

    python -m unittest rag.tests.phase11.test_text_normalization -v
"""

from pathlib import Path
import unittest

from rag.core.normalization import normalize_text


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "phase11_text_normalization.txt"


class TestPhase12TextNormalization(unittest.TestCase):
    """Validate normalize_text() against representative multilingual cases."""

    @classmethod
    def setUpClass(cls):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _record(self, lines: list[str]) -> None:
        OUTPUT_FILE.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

    def test_arabic_characters_are_normalized(self):
        """
        Arabic variants commonly extracted from PDFs should be normalized
        to their Persian equivalents.
        """

        source = "ي ى ك ة ۀ"
        expected = "ی ی ک ه ه"

        actual = normalize_text(source)

        self.assertEqual(actual, expected)

        self._record([
            "Phase 12 - Arabic Character Normalization",
            "=" * 80,
            "",
            f"Input:    {source}",
            f"Expected: {expected}",
            f"Actual:   {actual}",
        ])

    def test_unicode_nfkc_normalization_is_applied(self):
        """
        Unicode compatibility characters should be normalized through NFKC.
        """

        source = "ﻫﺘﻞ"
        expected = "هتل"

        actual = normalize_text(source)

        self.assertEqual(actual, expected)

        self._record([
            "Phase 12 - Unicode NFKC Normalization",
            "=" * 80,
            "",
            f"Input:    {source}",
            f"Expected: {expected}",
            f"Actual:   {actual}",
        ])

    def test_persian_time_values_are_reversed_when_extracted_backwards(self):
        """
        Reversed PDF-extracted Persian time values should be corrected.
        """

        cases = {
            "۰۰:۷": "۷:۰۰",
            "۰۳:۶": "۶:۳۰",
            "۰۳:۰۱": "۱۰:۳۰",
            "۰۰:۱۱": "۱۱:۰۰",
        }

        output_lines = [
            "Phase 12 - Persian Time Normalization",
            "=" * 80,
            "",
        ]

        for source, expected in cases.items():
            actual = normalize_text(source)

            self.assertEqual(
                actual,
                expected,
                msg=f"Failed to normalize time: {source}",
            )

            output_lines.append(
                f"{source} -> {actual}    [expected: {expected}]"
            )

        self._record(output_lines)

    def test_plain_numbers_are_reversed_when_required_by_pdf_extraction(self):
        """
        Plain digit sequences extracted in reversed order should be fixed.
        """

        cases = {
            "۵": "۵",
            "۵۰": "۰۵",
            "۱۴۰۵": "۵۰۴۱",
            "۱۲۳۴۵": "۵۴۳۲۱",
        }

        output_lines = [
            "Phase 12 - Plain Number Normalization",
            "=" * 80,
            "",
        ]

        for source, expected in cases.items():
            actual = normalize_text(source)

            self.assertEqual(
                actual,
                expected,
                msg=f"Unexpected normalization for number: {source}",
            )

            output_lines.append(
                f"{source} -> {actual}    [expected: {expected}]"
            )

        self._record(output_lines)

    def test_percentage_values_are_reversed_without_moving_percent_sign(self):
        """
        Percentage values should preserve the percent sign while fixing
        the digit sequence.
        """

        cases = {
            "۵۰%": "۰۵%",
            "۵۰٪": "۰۵٪",
            "۰۵%": "۵۰%",
            "۰۵٪": "۵۰٪",
        }

        output_lines = [
            "Phase 12 - Percentage Normalization",
            "=" * 80,
            "",
        ]

        for source, expected in cases.items():
            actual = normalize_text(source)

            self.assertEqual(
                actual,
                expected,
                msg=f"Failed to normalize percentage: {source}",
            )

            output_lines.append(
                f"{source} -> {actual}    [expected: {expected}]"
            )

        self._record(output_lines)

    def test_english_text_is_preserved(self):
        """
        English text and Latin alphanumeric identifiers should remain
        unchanged by Persian/Arabic character normalization.
        """

        cases = [
            "Hotel",
            "Breakfast Policy",
            "Qwen3-8B",
            "Phase 12",
            "RAG Platform",
        ]

        output_lines = [
            "Phase 12 - English Text Preservation",
            "=" * 80,
            "",
        ]

        for source in cases:
            actual = normalize_text(source)

            self.assertEqual(actual, source)

            output_lines.append(
                f"{source} -> {actual}"
            )

        self._record(output_lines)

    def test_mixed_persian_and_english_text_is_preserved(self):
        """
        Mixed-language text should remain semantically intact while Arabic
        character variants are normalized.
        """

        source = (
            "هتل Hilton Istanbul — Qwen3-8B "
            "Breakfast Policy ۱۴۰۵"
        )

        expected = (
            "هتل Hilton Istanbul — Qwen3-8B "
            "Breakfast Policy ۵۰۴۱"
        )

        actual = normalize_text(source)

        self.assertEqual(actual, expected)

        self._record([
            "Phase 12 - Mixed Persian/English Normalization",
            "=" * 80,
            "",
            f"Input:    {source}",
            f"Expected: {expected}",
            f"Actual:   {actual}",
        ])

    def test_realistic_hotel_breakfast_text(self):
        """
        A realistic multilingual hotel sentence should preserve its content
        while correcting PDF-extracted RTL/LTR number ordering.
        """

        source = (
            "هتل فور سیزنز باکو — باکو، آذربایجان )۵ ستاره( "
            "صبحانه بوفه از ساعت ۰۳:۶ تا ۰۳:۰۱ "
            "و آخرین بهروزرسانی: مرداد ۵۰۴۱"
        )

        expected = (
            "هتل فور سیزنز باکو — باکو، آذربایجان )۵ ستاره( "
            "صبحانه بوفه از ساعت ۶:۳۰ تا ۱۰:۳۰ "
            "و آخرین بهروزرسانی: مرداد ۱۴۰۵"
        )

        actual = normalize_text(source)

        self.assertEqual(actual, expected)

        self._record([
            "Phase 12 - Realistic Hotel Text",
            "=" * 80,
            "",
            f"Input:",
            source,
            "",
            f"Expected:",
            expected,
            "",
            f"Actual:",
            actual,
        ])


if __name__ == "__main__":
    unittest.main(verbosity=2)