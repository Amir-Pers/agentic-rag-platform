"""
Real-corpus chunk token statistics test for Phase 13.

Scope of this test:

    This test does NOT modify the current chunking strategy.

    Instead, it inspects the chunks that are already stored in the
    database and measures their token statistics using the local
    BGE-M3 tokenizer.

    The purpose is to understand the relationship between the current
    character-based chunking configuration and the actual number of
    tokenizer tokens.

    The collected statistics include:

        - Total number of chunks
        - Minimum token count
        - Maximum token count
        - Average token count
        - Median token count
        - Minimum character count
        - Maximum character count
        - Average character count
        - Average token/character ratio
        - Per-chunk token and character counts

Pipeline exercised:

    PostgreSQL
      ↓
    get_all_chunks()
      ↓
    Local BGE-M3 tokenizer
      ↓
    Token statistics
      ↓
    Output report

This test uses the tokenizer stored locally in:

    rag/tokenizer_assets/bge_m3_tokenizer.json

No network connection is required.

The output is written to:

    rag/tests/phase13/output/chunk_token_statistics.txt

Run from the project root:

    python -m unittest rag.tests.phase13.test_chunk_token_statistics -v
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
    / "chunk_token_statistics.txt"
)


class ChunkTokenStatisticsTests(unittest.TestCase):
    """Inspect token statistics of the existing real-corpus chunks."""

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
                "REAL-CORPUS CHUNK TOKEN STATISTICS - PHASE 13\n"
            )
            file.write("=" * 100 + "\n\n")

            file.write(
                "Tokenizer: BGE-M3\n"
            )
            file.write(
                "Tokenizer source: local tokenizer_assets/bge_m3_tokenizer.json\n"
            )
            file.write(
                "Current chunking: character-based\n"
            )
            file.write(
                "Current chunk size: 1000 characters\n"
            )
            file.write(
                "Current chunk overlap: 200 characters\n"
            )
            file.write("\n")

    @staticmethod
    def _calculate_statistics(chunks: list[dict]) -> dict:
        """
        Calculate aggregate character and token statistics.

        Args:
            chunks:
                Stored document chunks.

        Returns:
            A dictionary containing aggregate statistics.
        """

        character_counts = [
            len(chunk["content"])
            for chunk in chunks
        ]

        token_counts = [
            count_tokens(chunk["content"])
            for chunk in chunks
        ]

        ratios = [
            token_count / character_count
            for token_count, character_count in zip(
                token_counts,
                character_counts,
            )
            if character_count > 0
        ]

        return {
            "total_chunks": len(chunks),
            "min_tokens": min(token_counts),
            "max_tokens": max(token_counts),
            "average_tokens": statistics.mean(token_counts),
            "median_tokens": statistics.median(token_counts),
            "min_characters": min(character_counts),
            "max_characters": max(character_counts),
            "average_characters": statistics.mean(
                character_counts
            ),
            "median_characters": statistics.median(
                character_counts
            ),
            "average_token_character_ratio": statistics.mean(
                ratios
            ),
        }

    @classmethod
    def _write_statistics(
        cls,
        statistics_data: dict,
    ) -> None:
        """Write aggregate statistics to the output file."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                "AGGREGATE STATISTICS\n"
            )
            file.write("-" * 100 + "\n")

            file.write(
                f"Total chunks: "
                f"{statistics_data['total_chunks']}\n"
            )

            file.write(
                f"Min tokens: "
                f"{statistics_data['min_tokens']}\n"
            )

            file.write(
                f"Max tokens: "
                f"{statistics_data['max_tokens']}\n"
            )

            file.write(
                f"Average tokens: "
                f"{statistics_data['average_tokens']:.2f}\n"
            )

            file.write(
                f"Median tokens: "
                f"{statistics_data['median_tokens']:.2f}\n"
            )

            file.write(
                f"Min characters: "
                f"{statistics_data['min_characters']}\n"
            )

            file.write(
                f"Max characters: "
                f"{statistics_data['max_characters']}\n"
            )

            file.write(
                f"Average characters: "
                f"{statistics_data['average_characters']:.2f}\n"
            )

            file.write(
                f"Median characters: "
                f"{statistics_data['median_characters']:.2f}\n"
            )

            file.write(
                f"Average token/character ratio: "
                f"{statistics_data['average_token_character_ratio']:.4f}\n"
            )

            file.write("\n\n")

    @classmethod
    def _write_chunk_details(
        cls,
        chunks: list[dict],
    ) -> None:
        """Write token statistics for every stored chunk."""

        with cls.output_file.open(
            "a",
            encoding="utf-8",
        ) as file:
            file.write(
                "PER-CHUNK STATISTICS\n"
            )
            file.write("=" * 100 + "\n\n")

            for chunk in chunks:
                content = chunk["content"]

                character_count = len(content)
                token_count = count_tokens(content)

                ratio = (
                    token_count / character_count
                    if character_count > 0
                    else 0.0
                )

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
                    f"Page: "
                    f"{chunk['page']}\n"
                )

                file.write(
                    f"Character Count: "
                    f"{character_count}\n"
                )

                file.write(
                    f"Token Count: "
                    f"{token_count}\n"
                )

                file.write(
                    f"Token/Character Ratio: "
                    f"{ratio:.4f}\n"
                )

                file.write("\n")

    def test_real_corpus_token_statistics(self):
        """
        Calculate token statistics for all existing real-corpus chunks.

        The test validates that:

            - chunks exist,
            - chunk content is non-empty,
            - token counts are positive,
            - aggregate statistics can be calculated,
            - results are persisted for inspection.
        """

        chunks = get_all_chunks()

        self.assertGreater(
            len(chunks),
            0,
            "No chunks were found in the database.",
        )

        for chunk in chunks:
            self.assertIsInstance(
                chunk["content"],
                str,
            )

            self.assertTrue(
                chunk["content"].strip(),
                f"Chunk {chunk['id']} has empty content.",
            )

            token_count = count_tokens(
                chunk["content"]
            )

            self.assertGreater(
                token_count,
                0,
                f"Chunk {chunk['id']} has zero tokens.",
            )

        statistics_data = self._calculate_statistics(
            chunks
        )

        self._write_statistics(
            statistics_data
        )

        self._write_chunk_details(
            chunks
        )


if __name__ == "__main__":
    unittest.main()