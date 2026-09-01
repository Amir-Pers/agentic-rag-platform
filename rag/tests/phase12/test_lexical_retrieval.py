"""
Compare PostgreSQL FTS and BM25 retrieval.

This script:
- Runs the same queries against PostgreSQL FTS and BM25.
- Saves the Top-K results from both retrievers.
- Shows document, chunk, page, section, score, and content.
- Writes the output to an "output" directory next to this script.
- Does not modify the main RAG pipeline.

Run with:

    python -m rag.tests.phase12.test_lexical_retrieval
"""

from pathlib import Path
import sys

from rag.retrieval.bm25 import retrieve_bm25
from rag.retrieval.fts import retrieve_fts


TOP_K = 5


TEST_QUERIES = [
    "شرایط لغو رزرو هتل عباسی چیست؟",
    "ساعت ورود و خروج هتل اسپسناس چه زمانی است؟",
    "صبحانه چه ساعتی در هتل چمران سرو می‌شود؟",
    "قوانین اقامت مهمانان در هتل چمران چیست؟",
]


def print_results(
    retriever_name: str,
    results: list[dict],
) -> None:
    print()
    print("=" * 80)
    print(f"{retriever_name} — Top {TOP_K}")
    print("=" * 80)

    if not results:
        print("No results found.")
        return

    for rank, result in enumerate(results, start=1):
        print()
        print(f"Rank: {rank}")
        print(f"Chunk ID:      {result['id']}")
        print(f"Document ID:   {result['document_id']}")
        print(f"Chunk Index:   {result['chunk_index']}")
        print(f"Source:        {result['source']}")
        print(f"Page:          {result['page']}")
        print(f"Section:       {result['section']}")
        print(f"Score:         {result['score']}")
        print("-" * 80)
        print(result["content"])


def main() -> None:
    script_dir = Path(__file__).resolve().parent

    output_dir = script_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "lexical_retrieval_results.txt"

    original_stdout = sys.stdout

    try:
        with output_file.open(
            "w",
            encoding="utf-8",
        ) as f:
            sys.stdout = f

            for query in TEST_QUERIES:
                print()
                print("#" * 80)
                print(f"QUERY: {query}")
                print("#" * 80)

                fts_results = retrieve_fts(
                    query=query,
                    top_k=TOP_K,
                )

                bm25_results = retrieve_bm25(
                    query=query,
                    top_k=TOP_K,
                )

                print_results(
                    retriever_name="PostgreSQL FTS",
                    results=fts_results,
                )

                print_results(
                    retriever_name="BM25",
                    results=bm25_results,
                )

    finally:
        sys.stdout = original_stdout

    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()

