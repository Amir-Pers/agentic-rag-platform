"""
Real-corpus evaluation script for Hybrid Search + Reranking.

This script evaluates the retrieval pipeline on the real hotel corpus.

Pipeline:

    Query
      ↓
    Hybrid Search
      ↓
    Candidate Pool
      ↓
    BGE / Jina Reranker
      ↓
    Final Ranking

Rerankers:

    - bge
    - jina
    - none

The script does not use unittest assertions.

Its purpose is to inspect the actual behavior of the retrieval
and reranking pipeline before writing formal evaluation tests.

For each query and reranker, the following information is written
to a TXT file:

    - Query
    - Reranker
    - Candidate pool
    - Chunk metadata
    - Semantic score
    - Keyword score
    - Hybrid score
    - Reranker score
    - Final ranking

Run with:

    llama-server `
    -m "D:\Program Files\AI_Model\reranker\bge-reranker-v2-m3-Q4_K_M.gguf" `
    --reranking `
    -c 2048 `
    --port 8081

    llama-server `
    -m "D:\Program Files\AI_Model\reranker\jina-reranker-v2-base-multilingual-Q4_K_M.gguf" `
    --reranking `
    -c 2048 `
    --port 8082

    python -m scripts.evaluate_rerankers_real_corpus

Output:

    scripts/output/reranker_evaluation_real_corpus.txt
"""

import os

from rag.retrieval.hybrid_search import retrieve_hybrid
from rag.reranker.service import get_reranker


OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "output",
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "reranker_evaluation_real_corpus.txt",
)


QUERIES = [
    "لغو رزرو هتل قصر طلایی ",
    "قوانین و مقررات اقامت در هتل درویشی",
    "ساعت ورود و خروج هتل اسپیناس پالاس",
    "شرایط و قوانین رزرو اتاق در هتل هیلتون استانبول",
    "شرایط صبحانه هتل فور سیزن باکو",
    "امکانات هتل چمران",
]


CANDIDATE_TOP_K = 10
FINAL_TOP_K = 5

SEMANTIC_TOP_K = 10
KEYWORD_TOP_K = 10

KEYWORD_ENGINE = "bm25"

SEMANTIC_WEIGHT = 0.8
KEYWORD_WEIGHT = 0.2


RERANKERS = [
    "bge",
    "jina",
    "none",
]


def write_separator(file, char="=", length=90):
    file.write(char * length)
    file.write("\n")


def write_chunk(
    file,
    chunk,
    rank=None,
    include_reranker_score=False,
):
    if rank is not None:
        file.write(
            f"Rank: {rank}\n"
        )

    file.write(
        f"Chunk ID: {chunk.get('id')}\n"
    )

    file.write(
        f"Document ID: "
        f"{chunk.get('document_id')}\n"
    )

    file.write(
        f"Chunk Index: "
        f"{chunk.get('chunk_index')}\n"
    )

    file.write(
        f"Source: "
        f"{chunk.get('source')}\n"
    )

    file.write(
        f"Page: "
        f"{chunk.get('page')}\n"
    )

    file.write(
        f"Section: "
        f"{chunk.get('section')}\n"
    )

    file.write(
        f"Distance: "
        f"{chunk.get('distance')}\n"
    )

    file.write(
        f"Semantic Score: "
        f"{chunk.get('semantic_score')}\n"
    )

    file.write(
        f"Keyword Score: "
        f"{chunk.get('keyword_score')}\n"
    )

    file.write(
        f"Hybrid Score: "
        f"{chunk.get('hybrid_score')}\n"
    )

    if include_reranker_score:
        file.write(
            f"Reranker Score: "
            f"{chunk.get('reranker_score')}\n"
        )

    file.write("Content:\n")
    file.write(
        f"{chunk.get('content')}\n"
    )


def run_evaluation():
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        write_separator(file)

        file.write(
            "HYBRID + RERANKER "
            "REAL CORPUS EVALUATION\n"
        )

        write_separator(file)

        file.write(
            "Corpus: documents/hotels/\n"
        )

        file.write(
            f"Candidate Top-K: "
            f"{CANDIDATE_TOP_K}\n"
        )

        file.write(
            f"Final Top-K: "
            f"{FINAL_TOP_K}\n"
        )

        file.write(
            f"Semantic Top-K: "
            f"{SEMANTIC_TOP_K}\n"
        )

        file.write(
            f"Keyword Top-K: "
            f"{KEYWORD_TOP_K}\n"
        )

        file.write(
            f"Keyword Engine: "
            f"{KEYWORD_ENGINE}\n"
        )

        file.write(
            f"Semantic Weight: "
            f"{SEMANTIC_WEIGHT}\n"
        )

        file.write(
            f"Keyword Weight: "
            f"{KEYWORD_WEIGHT}\n"
        )

        file.write("\n")

        for query_number, query in enumerate(
            QUERIES,
            start=1,
        ):

            write_separator(file)

            file.write(
                f"QUERY {query_number}\n"
            )

            write_separator(file)

            file.write(
                f"Query: {query}\n"
            )

            file.write("\n")

            # ---------------------------------------------------
            # Hybrid Search
            # ---------------------------------------------------

            candidates = retrieve_hybrid(
                query=query,
                candidate_top_k=CANDIDATE_TOP_K,
                semantic_top_k=SEMANTIC_TOP_K,
                keyword_top_k=KEYWORD_TOP_K,
                keyword_engine=KEYWORD_ENGINE,
                semantic_weight=SEMANTIC_WEIGHT,
                keyword_weight=KEYWORD_WEIGHT,
            )

            file.write(
                "CANDIDATE POOL\n"
            )

            write_separator(
                file,
                char="-",
            )

            file.write(
                f"Candidate Count: "
                f"{len(candidates)}\n\n"
            )

            for rank, candidate in enumerate(
                candidates,
                start=1,
            ):
                write_chunk(
                    file=file,
                    chunk=candidate,
                    rank=rank,
                )

                file.write("\n")
                file.write(
                    "-" * 90
                )
                file.write("\n\n")

            # ---------------------------------------------------
            # Rerankers
            # ---------------------------------------------------

            for reranker_name in RERANKERS:

                file.write("\n")

                write_separator(file)

                file.write(
                    f"RERANKER: "
                    f"{reranker_name.upper()}\n"
                )

                write_separator(file)

                reranker = get_reranker(
                    reranker_name
                )

                results = reranker.rerank(
                    query=query,
                    candidates=candidates,
                    top_k=FINAL_TOP_K,
                )

                file.write(
                    f"Final Result Count: "
                    f"{len(results)}\n\n"
                )

                for rank, result in enumerate(
                    results,
                    start=1,
                ):
                    write_chunk(
                        file=file,
                        chunk=result,
                        rank=rank,
                        include_reranker_score=(
                            reranker_name != "none"
                        ),
                    )

                    file.write("\n")

                    file.write(
                        "-" * 90
                    )

                    file.write("\n\n")

    print(
        "Evaluation completed."
    )

    print(
        f"Output: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    run_evaluation()