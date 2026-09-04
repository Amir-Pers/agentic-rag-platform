"""
Real-corpus token overlap analysis for Phase 13.

Scope of this test:

    This test does NOT modify the production chunking pipeline.

    Instead, it simulates token-based chunking on the real corpus
    using the local BGE-M3 tokenizer and compares candidate
    chunk-size / overlap configurations.

    The goal is to understand how different token overlaps affect:

        1. Number of generated chunks.
        2. Chunk token distribution.
        3. Actual token overlap between consecutive chunks.
        4. Corpus coverage and chunk boundaries.

Candidate configurations:

    - 256 / 32
    - 256 / 48
    - 256 / 64
    - 256 / 96
    - 320 / 48
    - 320 / 64
    - 320 / 96

Pipeline exercised:

    Real Corpus
      ↓
    Local BGE-M3 tokenizer
      ↓
    Token-based chunk simulation
      ↓
    Candidate configuration analysis
      ↓
    Statistics + comparison report

The output is written to:

    rag/tests/phase13/output/token_overlap_analysis.txt

Run from the project root:

    python -m rag.tests.phase13.test_token_overlap_analysis
"""


import unittest
from pathlib import Path
from statistics import mean, median

from langchain_core.documents import Document

from rag.ingestion.pdf_loader import load_pdf
from rag.retrieval.tokenization import tokenize_text


PROJECT_ROOT = Path(__file__).resolve().parents[3]

CORPUS_DIR = (
    PROJECT_ROOT
    / "documents"
    / "hotels"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase13"
    / "output"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "token_overlap_analysis.txt"
)


CANDIDATES = [
    {
        "chunk_size": 256,
        "overlap": 32,
    },
    {
        "chunk_size": 256,
        "overlap": 48,
    },
    {
        "chunk_size": 256,
        "overlap": 64,
    },
    {
        "chunk_size": 256,
        "overlap": 96,
    },
    {
        "chunk_size": 320,
        "overlap": 48,
    },
    {
        "chunk_size": 320,
        "overlap": 64,
    },
    {
        "chunk_size": 320,
        "overlap": 96,
    },
]


def simulate_token_chunks(
    token_ids: list[int],
    chunk_size: int,
    overlap: int,
) -> list[list[int]]:
    """
    Simulate token-based chunking for a single token sequence.

    Args:
        token_ids:
            Token IDs representing one document/page.

        chunk_size:
            Maximum number of tokens per chunk.

        overlap:
            Number of tokens shared between consecutive chunks.

    Returns:
        A list of token-id chunks.

    Raises:
        ValueError:
            If chunk_size is invalid or overlap is greater than
            or equal to chunk_size.
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than 0."
        )

    if overlap < 0:
        raise ValueError(
            "overlap cannot be negative."
        )

    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size."
        )

    if not token_ids:
        return []

    chunks = []

    start = 0
    step = chunk_size - overlap

    while start < len(token_ids):
        end = start + chunk_size

        chunks.append(
            token_ids[start:end]
        )

        if end >= len(token_ids):
            break

        start += step

    return chunks


def calculate_actual_overlap(
    first_chunk: list[int],
    second_chunk: list[int],
) -> int:
    """
    Calculate the actual token overlap between two consecutive
    simulated chunks.

    Args:
        first_chunk:
            First token chunk.

        second_chunk:
            Following token chunk.

    Returns:
        Number of shared tokens at the boundary.
    """

    if not first_chunk or not second_chunk:
        return 0

    max_possible = min(
        len(first_chunk),
        len(second_chunk),
    )

    for size in range(
        max_possible,
        0,
        -1,
    ):
        if first_chunk[-size:] == second_chunk[:size]:
            return size

    return 0


def load_corpus() -> list[Document]:
    """
    Load the Phase 13 real corpus.

    Returns:
        A list of normalized page Documents.

    Raises:
        FileNotFoundError:
            If the corpus directory does not exist or contains
            no PDF files.
    """

    if not CORPUS_DIR.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {CORPUS_DIR}"
        )

    pdf_files = sorted(
        CORPUS_DIR.glob("*.pdf")
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {CORPUS_DIR}"
        )

    documents = []

    for document_index, file_path in enumerate(
        pdf_files,
        start=1,
    ):
        documents.extend(
            load_pdf(
                file_path=file_path,
                document_id=document_index,
            )
        )

    return documents


def analyze_configuration(
    documents: list[Document],
    chunk_size: int,
    overlap: int,
) -> dict:
    """
    Analyze one token-based chunking configuration.

    The simulation is performed independently for every loaded
    document/page.

    Args:
        documents:
            Real corpus documents.

        chunk_size:
            Maximum tokens per chunk.

        overlap:
            Tokens shared between consecutive chunks.

    Returns:
        Statistics for the configuration.
    """

    all_chunks = []
    actual_overlaps = []

    source_statistics = {}

    for document in documents:
        token_ids = tokenize_text(
            document.page_content
        )

        chunks = simulate_token_chunks(
            token_ids=token_ids,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        source = document.metadata.get(
            "source",
            "<unknown>",
        )

        source_statistics.setdefault(
            source,
            0,
        )

        source_statistics[source] += len(
            chunks
        )

        all_chunks.extend(
            chunks
        )

        for index in range(
            len(chunks) - 1
        ):
            actual_overlap = calculate_actual_overlap(
                chunks[index],
                chunks[index + 1],
            )

            actual_overlaps.append(
                actual_overlap
            )

    chunk_lengths = [
        len(chunk)
        for chunk in all_chunks
    ]

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": len(all_chunks),
        "min_tokens": min(chunk_lengths)
        if chunk_lengths
        else 0,
        "max_tokens": max(chunk_lengths)
        if chunk_lengths
        else 0,
        "average_tokens": mean(chunk_lengths)
        if chunk_lengths
        else 0.0,
        "median_tokens": median(chunk_lengths)
        if chunk_lengths
        else 0.0,
        "average_actual_overlap": mean(
            actual_overlaps
        )
        if actual_overlaps
        else 0.0,
        "min_actual_overlap": min(
            actual_overlaps
        )
        if actual_overlaps
        else 0,
        "max_actual_overlap": max(
            actual_overlaps
        )
        if actual_overlaps
        else 0,
        "source_statistics": source_statistics,
    }


class TokenOverlapAnalysisTests(unittest.TestCase):
    """Integration tests for Phase 13 token-overlap analysis."""

    @classmethod
    def setUpClass(cls):
        """Prepare corpus and output file."""

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        cls.documents = load_corpus()

        cls.results = []

        for candidate in CANDIDATES:
            result = analyze_configuration(
                documents=cls.documents,
                chunk_size=candidate["chunk_size"],
                overlap=candidate["overlap"],
            )

            cls.results.append(result)

        cls.output_file = OUTPUT_FILE

        cls._write_report()

    @classmethod
    def _write_report(cls):
        """Write the complete Phase 13 analysis report."""

        with cls.output_file.open(
            "w",
            encoding="utf-8",
        ) as file:

            file.write(
                "REAL-CORPUS TOKEN OVERLAP ANALYSIS - PHASE 13\n"
            )

            file.write(
                "=" * 100 + "\n\n"
            )

            file.write(
                "Tokenizer: BGE-M3\n"
            )

            file.write(
                "Tokenizer source: local tokenizer_assets/bge_m3_tokenizer.json\n"
            )

            file.write(
                f"Corpus directory: {CORPUS_DIR}\n"
            )

            file.write(
                f"Total source documents/pages: "
                f"{len(cls.documents)}\n\n"
            )

            file.write(
                "CANDIDATE CONFIGURATIONS\n"
            )

            file.write(
                "-" * 100 + "\n"
            )

            for candidate in CANDIDATES:
                file.write(
                    f"Chunk Size: {candidate['chunk_size']} tokens | "
                    f"Overlap: {candidate['overlap']} tokens | "
                    f"Overlap Ratio: "
                    f"{candidate['overlap'] / candidate['chunk_size']:.2%}\n"
                )

            file.write("\n")

            file.write(
                "CONFIGURATION COMPARISON\n"
            )

            file.write(
                "=" * 100 + "\n\n"
            )

            for result in cls.results:
                file.write(
                    f"Chunk Size: "
                    f"{result['chunk_size']} tokens\n"
                )

                file.write(
                    f"Overlap: "
                    f"{result['overlap']} tokens\n"
                )

                file.write(
                    f"Overlap Ratio: "
                    f"{result['overlap'] / result['chunk_size']:.2%}\n"
                )

                file.write(
                    f"Total Chunks: "
                    f"{result['total_chunks']}\n"
                )

                file.write(
                    f"Minimum Tokens: "
                    f"{result['min_tokens']}\n"
                )

                file.write(
                    f"Maximum Tokens: "
                    f"{result['max_tokens']}\n"
                )

                file.write(
                    f"Average Tokens: "
                    f"{result['average_tokens']:.2f}\n"
                )

                file.write(
                    f"Median Tokens: "
                    f"{result['median_tokens']:.2f}\n"
                )

                file.write(
                    f"Average Actual Overlap: "
                    f"{result['average_actual_overlap']:.2f}\n"
                )

                file.write(
                    f"Minimum Actual Overlap: "
                    f"{result['min_actual_overlap']}\n"
                )

                file.write(
                    f"Maximum Actual Overlap: "
                    f"{result['max_actual_overlap']}\n"
                )

                file.write("\n")

            file.write(
                "CHUNK COUNT COMPARISON\n"
            )

            file.write(
                "=" * 100 + "\n\n"
            )

            for result in sorted(
                cls.results,
                key=lambda item: item["total_chunks"],
            ):
                file.write(
                    f"{result['chunk_size']} / "
                    f"{result['overlap']} → "
                    f"{result['total_chunks']} chunks\n"
                )

            file.write("\n")

            file.write(
                "PER-SOURCE CHUNK COUNTS\n"
            )

            file.write(
                "=" * 100 + "\n\n"
            )

            for result in cls.results:
                file.write(
                    f"Configuration: "
                    f"{result['chunk_size']} / "
                    f"{result['overlap']}\n"
                )

                for source, count in sorted(
                    result["source_statistics"].items()
                ):
                    file.write(
                        f"    {source}: {count}\n"
                    )

                file.write("\n")


    def test_corpus_is_not_empty(self):
        """The real corpus must contain documents."""

        self.assertGreater(
            len(self.documents),
            0,
        )


    def test_candidate_results_exist(self):
        """Every candidate configuration must produce results."""

        self.assertEqual(
            len(self.results),
            len(CANDIDATES),
        )

        for result in self.results:
            self.assertGreater(
                result["total_chunks"],
                0,
            )


    def test_chunk_size_is_respected(self):
        """No simulated chunk may exceed its configured token budget."""

        for result in self.results:
            self.assertLessEqual(
                result["max_tokens"],
                result["chunk_size"],
            )


    def test_overlap_is_valid(self):
        """Configured overlap must always be smaller than chunk size."""

        for candidate in CANDIDATES:
            self.assertGreaterEqual(
                candidate["overlap"],
                0,
            )

            self.assertLess(
                candidate["overlap"],
                candidate["chunk_size"],
            )


if __name__ == "__main__":
    unittest.main()