"""
Real-corpus token budget analysis for Phase 13.

Scope of this test:

    This test does NOT modify the current chunking strategy and does
    NOT re-ingest any documents.

    Instead, it analyzes the existing chunks stored in PostgreSQL
    using the local BGE-M3 tokenizer.

    The purpose is to identify reasonable token-size candidates for
    the next Phase 13 experiments.

    Candidate token budgets are compared against the current corpus
    to determine:

        - How many chunks fit within each token budget.
        - What percentage of chunks fit within each budget.
        - How many chunks exceed each budget.
        - How much the current chunk distribution exceeds each budget.

    This is a diagnostic analysis only. It does not determine the
    optimal chunk size. The final decision must be validated through
    retrieval, reranking, and end-to-end RAG evaluation.

Pipeline exercised:

    PostgreSQL
      ↓
    get_all_chunks()
      ↓
    Local BGE-M3 tokenizer
      ↓
    Token budget analysis
      ↓
    Output report

Current corpus:

    Existing character-based chunks with:

        chunk_size = 1000 characters
        chunk_overlap = 200 characters

Candidate token budgets:

    - 128 tokens
    - 192 tokens
    - 256 tokens
    - 320 tokens
    - 384 tokens
    - 512 tokens

The tokenizer is loaded entirely from the local project asset:

    rag/tokenizer_assets/bge_m3_tokenizer.json

No network connection is required.

The output is written to:

    rag/tests/phase13/output/token_budget_analysis.txt

Run from the project root:

    python -m unittest rag.tests.phase13.test_token_budget_analysis -v
"""

import statistics
import unittest
from pathlib import Path

from rag.retrieval.tokenization import count_tokens
from rag.storage.vector_store import get_all_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase13"
    / "output"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "token_budget_analysis.txt"
)


TOKEN_BUDGETS = [
    128,
    192,
    256,
    320,
    384,
    512,
]


class TokenBudgetAnalysisTests(unittest.TestCase):
    """Analyze candidate token budgets against the real corpus."""

    @classmethod
    def setUpClass(cls):
        """Prepare the output directory and result file."""

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        cls.output_file = OUTPUT_FILE

        with cls.output_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(
                "REAL-CORPUS TOKEN BUDGET ANALYSIS - PHASE 13\n"
            )
            file.write("=" * 100 + "\n\n")

            file.write(
                "Tokenizer: BGE-M3\n"
            )
            file.write(
                "Tokenizer source: "
                "local tokenizer_assets/bge_m3_tokenizer.json\n"
            )

            file.write("\n")

            file.write(
                "Current chunking:\n"
            )
            file.write(
                "    chunk_size = 1000 characters\n"
            )
            file.write(
                "    chunk_overlap = 200 characters\n"
            )

            file.write("\n")

            file.write(
                "Candidate token budgets:\n"
            )

            for budget in TOKEN_BUDGETS:
                file.write(
                    f"    - {budget} tokens\n"
                )

            file.write("\n")

    @staticmethod
    def _get_token_counts(
        chunks: list[dict],
    ) -> list[int]:
        """
        Calculate token counts for all existing chunks.

        Args:
            chunks:
                Existing stored chunks.

        Returns:
            Token count for each chunk.
        """

        return [
            count_tokens(chunk["content"])
            for chunk in chunks
        ]

    @staticmethod
    def _analyze_budget(
        token_counts: list[int],
        budget: int,
    ) -> dict:
        """
        Analyze one token budget against the corpus.

        Args:
            token_counts:
                Token counts for all existing chunks.

            budget:
                Candidate token budget.

        Returns:
            Statistics for the specified token budget.
        """

        total_chunks = len(token_counts)

        fitting_chunks = sum(
            token_count <= budget
            for token_count in token_counts
        )

        exceeding_chunks = (
            total_chunks - fitting_chunks
        )

        fitting_percentage = (
            fitting_chunks / total_chunks * 100
        )

        exceeding_percentage = (
            exceeding_chunks / total_chunks * 100
        )

        excess_tokens = [
            token_count - budget
            for token_count in token_counts
            if token_count > budget
        ]

        average_excess = (
            statistics.mean(excess_tokens)
            if excess_tokens
            else 0.0
        )

        maximum_excess = (
            max(excess_tokens)
            if excess_tokens
            else 0
        )

        return {
            "budget": budget,
            "fitting_chunks": fitting_chunks,
            "fitting_percentage": fitting_percentage,
            "exceeding_chunks": exceeding_chunks,
            "exceeding_percentage": exceeding_percentage,
            "average_excess": average_excess,
            "maximum_excess": maximum_excess,
        }

    @classmethod
    def _write_summary(
        cls,
        token_counts: list[int],
    ) -> None:
        """Write corpus-level token distribution statistics."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                "CURRENT CORPUS TOKEN DISTRIBUTION\n"
            )
            file.write("-" * 100 + "\n")

            file.write(
                f"Total chunks: {len(token_counts)}\n"
            )

            file.write(
                f"Minimum tokens: {min(token_counts)}\n"
            )

            file.write(
                f"Maximum tokens: {max(token_counts)}\n"
            )

            file.write(
                f"Average tokens: "
                f"{statistics.mean(token_counts):.2f}\n"
            )

            file.write(
                f"Median tokens: "
                f"{statistics.median(token_counts):.2f}\n"
            )

            file.write("\n")

    @classmethod
    def _write_budget_analysis(
        cls,
        analyses: list[dict],
    ) -> None:
        """Write the candidate token budget comparison."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                "TOKEN BUDGET COMPARISON\n"
            )
            file.write("=" * 100 + "\n\n")

            for analysis in analyses:
                file.write(
                    f"Token Budget: "
                    f"{analysis['budget']}\n"
                )

                file.write(
                    f"Chunks within budget: "
                    f"{analysis['fitting_chunks']}\n"
                )

                file.write(
                    f"Percentage within budget: "
                    f"{analysis['fitting_percentage']:.2f}%\n"
                )

                file.write(
                    f"Chunks exceeding budget: "
                    f"{analysis['exceeding_chunks']}\n"
                )

                file.write(
                    f"Percentage exceeding budget: "
                    f"{analysis['exceeding_percentage']:.2f}%\n"
                )

                file.write(
                    f"Average excess tokens: "
                    f"{analysis['average_excess']:.2f}\n"
                )

                file.write(
                    f"Maximum excess tokens: "
                    f"{analysis['maximum_excess']}\n"
                )

                file.write("\n")

    @classmethod
    def _write_distribution(
        cls,
        chunks: list[dict],
        token_counts: list[int],
    ) -> None:
        """Write per-chunk token counts for further inspection."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                "PER-CHUNK TOKEN DISTRIBUTION\n"
            )
            file.write("=" * 100 + "\n\n")

            chunk_data = list(
                zip(
                    chunks,
                    token_counts,
                )
            )

            chunk_data.sort(
                key=lambda item: item[1],
                reverse=True,
            )

            for chunk, token_count in chunk_data:
                file.write(
                    f"Chunk ID: {chunk['id']}\n"
                )

                file.write(
                    f"Document ID: "
                    f"{chunk['document_id']}\n"
                )

                file.write(
                    f"Chunk Index: "
                    f"{chunk['chunk_index']}\n"
                )

                file.write(
                    f"Source: "
                    f"{chunk['source']}\n"
                )

                file.write(
                    f"Character Count: "
                    f"{len(chunk['content'])}\n"
                )

                file.write(
                    f"Token Count: "
                    f"{token_count}\n"
                )

                file.write("\n")

    def test_real_corpus_token_budgets(self):
        """
        Analyze candidate token budgets using existing chunks.

        The test validates that:

            - the corpus contains chunks,
            - every chunk has valid content,
            - token counts are positive,
            - every candidate budget produces valid statistics,
            - the analysis is persisted for inspection.
        """

        chunks = get_all_chunks()

        self.assertGreater(
            len(chunks),
            0,
            "No chunks were found in the database.",
        )

        token_counts = self._get_token_counts(
            chunks
        )

        self.assertEqual(
            len(token_counts),
            len(chunks),
        )

        for chunk, token_count in zip(
            chunks,
            token_counts,
        ):
            self.assertIsInstance(
                chunk["content"],
                str,
            )

            self.assertTrue(
                chunk["content"].strip(),
                f"Chunk {chunk['id']} has empty content.",
            )

            self.assertGreater(
                token_count,
                0,
                f"Chunk {chunk['id']} has zero tokens.",
            )

        analyses = [
            self._analyze_budget(
                token_counts,
                budget,
            )
            for budget in TOKEN_BUDGETS
        ]

        for analysis in analyses:
            self.assertGreaterEqual(
                analysis["fitting_chunks"],
                0,
            )

            self.assertLessEqual(
                analysis["fitting_chunks"],
                len(chunks),
            )

            self.assertGreaterEqual(
                analysis["exceeding_chunks"],
                0,
            )

            self.assertLessEqual(
                analysis["exceeding_chunks"],
                len(chunks),
            )

            self.assertAlmostEqual(
                (
                    analysis["fitting_chunks"]
                    + analysis["exceeding_chunks"]
                ),
                len(chunks),
            )

            self.assertGreaterEqual(
                analysis["fitting_percentage"],
                0.0,
            )

            self.assertLessEqual(
                analysis["fitting_percentage"],
                100.0,
            )

        self._write_summary(
            token_counts
        )

        self._write_budget_analysis(
            analyses
        )

        self._write_distribution(
            chunks,
            token_counts,
        )


if __name__ == "__main__":
    unittest.main()