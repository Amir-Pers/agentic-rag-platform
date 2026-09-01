"""
Phase 11 - RAG Response Metadata

Verify that source, page, and section metadata survive the complete
RAG pipeline and reach the final RAGResponse.

The tests use real hotel-specific questions so that retrieval,
section extraction, and source mapping are exercised together.

Run with:

   python -m unittest rag.tests.phase11.test_rag_response_metadata -v
"""

from pathlib import Path
import unittest

from rag.core.rag_pipeline import answer_question


OUTPUT_FILE = Path(
    "rag/tests/phase11/output/rag_response_metadata.txt"
)


class TestPhase11RAGResponseMetadata(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        OUTPUT_FILE.write_text(
            "Phase 11 - RAG Response Metadata Output\n\n",
            encoding="utf-8",
        )

    def _run_query(self, question: str):
        response = answer_question(
            question,
            top_k=5,
        )

        with OUTPUT_FILE.open("a", encoding="utf-8") as file:
            file.write("=" * 80 + "\n")
            file.write(f"Question: {question}\n")
            file.write(f"Answer: {response.answer}\n")
            file.write("-" * 80 + "\n")

            for source in response.sources:
                file.write(
                    f"chunk_id={source.chunk_id}\n"
                    f"source={source.source}\n"
                    f"page={source.page}\n"
                    f"section={source.section}\n"
                    f"content={source.content}\n"
                )
                file.write("-" * 80 + "\n")

        return response

    def test_abbasi_cancellation_metadata_reaches_response(self):
        """
        A real question about Abbasi hotel's cancellation policy should
        return a source with the cancellation section metadata.
        """

        response = self._run_query(
            "شرایط لغو رزرو هتل عباسی اصفهان چیست؟"
        )

        self.assertTrue(response.sources)

        matching_sources = [
            source
            for source in response.sources
            if source.source == "abbasi.pdf"
            and source.section
            and "لغو" in source.section
        ]

        self.assertTrue(
            matching_sources,
            "Abbasi cancellation section did not reach "
            "the final RAG response.",
        )

    def test_ghasre_talaee_checkin_metadata_reaches_response(self):
        """
        A real question about Burj Al Arab check-in/out policy should
        return a source with the correct section metadata.
        """

        response = self._run_query(
            "ساعت استاندارد ورود و خروج هتل قصر طلایی چند است؟"
        )

        self.assertTrue(response.sources)

        matching_sources = [
            source
            for source in response.sources
            if source.source == "ghasre_talaee.pdf"
            and source.section
            and "ورود و خروج" in source.section
        ]

        self.assertTrue(
            matching_sources,
            "Ghasre Talaee check-in/out section did not reach "
            "the final RAG response.",
        )

    def test_sources_preserve_required_metadata(self):
        """
        Final RAG sources must preserve source and page metadata.
        Section must also be present as a field, although its value
        may legitimately be None for an unsectioned chunk.
        """

        response = self._run_query(
            "قوانین و مقررات هتل چمران شیراز چیست؟"
        )

        self.assertTrue(response.sources)

        for source in response.sources:
            self.assertIsNotNone(source.source)
            self.assertIsNotNone(source.page)
            self.assertTrue(
                hasattr(source, "section")
            )


if __name__ == "__main__":
    unittest.main()