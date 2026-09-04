"""
Real-corpus retrieval evaluation for Phase 13.

Purpose:

    Compare token-based chunking configurations by measuring their
    effect on embedding-based retrieval quality.

Scope of this test:

    This test evaluates chunking + embedding retrieval only.

    It does NOT evaluate:

        - reranking
        - hybrid search
        - LLM answer generation
        - citation generation
        - database persistence

    The goal is to isolate one question:

        "Which chunk size / overlap configuration produces better
         retrieval results on the real hotel corpus?"

Pipeline exercised:

    Source documents
      ↓
    Token-based chunking
      ↓
    BGE-M3 embedding
      ↓
    Cosine similarity
      ↓
    Top-K retrieval
      ↓
    Recall@K + first relevant rank

Candidate configurations:

    256 / 32
    256 / 48
    256 / 64
    256 / 96
    320 / 48
    320 / 64
    320 / 96

The test uses a small manually-defined evaluation set.
Each query has an expected source document.

Run from the project root:

    python -m rag.tests.phase13.test_token_chunk_retrieval
"""

from pathlib import Path

import numpy as np

from rag.retrieval.embeddings.service import get_embedding_provider
from rag.ingestion.pdf_loader import load_pdf
from rag.ingestion.chunking import split_documents


CORPUS_DIR = (
    Path(__file__).resolve().parents[3]
    / "documents"
    / "hotels"
)

CONFIGURATIONS = [
    (256, 32),
    (256, 48),
    (256, 64),
    (256, 96),
    (320, 48),
    (320, 64),
    (320, 96),
]

TOP_K_VALUES = (1, 3, 5)

EVALUATION_QUERIES = [
    {
        "query": "ساعت ورود و خروج هتل برج العرب چه زمانی است؟",
        "expected_source": "burj_al_arab.pdf",
    },
    {
        "query": "صبحانه هتل برج العرب از چه ساعتی سرو می‌شود؟",
        "expected_source": "burj_al_arab.pdf",
    },
    {
        "query": "هتل چمران چند طبقه دارد؟",
        "expected_source": "chamran.pdf",
    },
    {
        "query": "هتل عباسی در کدام شهر قرار دارد؟",
        "expected_source": "abbasi.pdf",
    },
    {
        "query": "هتل داریوش چه امکاناتی برای مهمانان دارد؟",
        "expected_source": "dariush.pdf",
    },
    {
        "query": "هتل اسپیناس پالاس در کدام شهر قرار دارد؟",
        "expected_source": "espinas_palace.pdf",
    },
    {
        "query": "هتل چهار فصل باکو چه امکاناتی دارد؟",
        "expected_source": "four_seasons_baku.pdf",
    },
    {
        "query": "هتل پارسیان آزادی در کجا قرار دارد؟",
        "expected_source": "parsian_azadi.pdf",
    },
]


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """
    Calculate cosine similarity between two embedding vectors.
    """

    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


def load_corpus():
    """
    Load all PDF pages from the real hotel corpus.

    Returns:
        A list of normalized LangChain Documents.
    """

    documents = []

    pdf_files = sorted(
        CORPUS_DIR.glob("*.pdf")
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {CORPUS_DIR}"
        )

    for document_id, file_path in enumerate(
        pdf_files,
        start=1,
    ):
        documents.extend(
            load_pdf(
                file_path=file_path,
                document_id=document_id,
            )
        )

    return documents


def build_chunks(
    documents,
    chunk_size: int,
    chunk_overlap: int,
):
    """
    Build token-based chunks for one configuration.
    """

    return split_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        unit="tokens",
    )


def embed_chunks(chunks):
    """
    Generate BGE-M3 embeddings for all chunks.
    """

    embeddings = []

    total = len(chunks)

    for index, chunk in enumerate(chunks, start=1):
        print(
            f"    Embedding chunk "
            f"{index}/{total}",
            end="\r",
        )

        embedding_provider = get_embedding_provider(
            provider="ollama",
            model="bge-m3",
        )


        embeddings.append(
            embedding_provider.embed_text(
                chunk.page_content
            )
        )

    print()

    return embeddings


def retrieve(
    query_embedding,
    chunks,
    chunk_embeddings,
):
    """
    Rank chunks by cosine similarity to the query.
    """

    scored_chunks = []

    for chunk, embedding in zip(
        chunks,
        chunk_embeddings,
    ):
        score = cosine_similarity(
            query_embedding,
            embedding,
        )

        scored_chunks.append(
            (
                score,
                chunk,
            )
        )

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return scored_chunks


def evaluate_configuration(
    documents,
    chunk_size: int,
    chunk_overlap: int,
):
    """
    Evaluate one chunking configuration.

    Returns:
        A dictionary containing retrieval metrics and
        per-query results.
    """

    chunks = build_chunks(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    print(
        f"    Total chunks: {len(chunks)}"
    )

    chunk_embeddings = embed_chunks(
        chunks
    )

    recall_counts = {
        k: 0
        for k in TOP_K_VALUES
    }

    first_relevant_ranks = []

    query_results = []

    for evaluation in EVALUATION_QUERIES:
        query = evaluation["query"]
        expected_source = evaluation["expected_source"]

        embedding_provider = get_embedding_provider(
            provider="ollama",
            model="bge-m3",
        )

        query_embedding = embedding_provider.embed_text(
            query
        )

        ranked_chunks = retrieve(
            query_embedding=query_embedding,
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
        )

        relevant_rank = None

        for rank, (_, chunk) in enumerate(
            ranked_chunks,
            start=1,
        ):
            source = chunk.metadata.get(
                "source"
            )

            if source == expected_source:
                relevant_rank = rank
                break

        if relevant_rank is not None:
            first_relevant_ranks.append(
                relevant_rank
            )

            for k in TOP_K_VALUES:
                if relevant_rank <= k:
                    recall_counts[k] += 1

        query_results.append(
            {
                "query": query,
                "expected_source": expected_source,
                "first_relevant_rank": relevant_rank,
                "top_source": (
                    ranked_chunks[0][1]
                    .metadata
                    .get("source")
                    if ranked_chunks
                    else None
                ),
                "top_score": (
                    ranked_chunks[0][0]
                    if ranked_chunks
                    else None
                ),
            }
        )

    total_queries = len(
        EVALUATION_QUERIES
    )

    recalls = {
        k: recall_counts[k] / total_queries
        for k in TOP_K_VALUES
    }

    mean_rank = (
        sum(first_relevant_ranks)
        / len(first_relevant_ranks)
        if first_relevant_ranks
        else None
    )

    return {
        "chunk_count": len(chunks),
        "recall": recalls,
        "mean_first_relevant_rank": mean_rank,
        "query_results": query_results,
    }


def print_configuration_results(
    chunk_size: int,
    chunk_overlap: int,
    result,
):
    """
    Print summary metrics for one configuration.
    """

    print(
        f"\nChunk Size: {chunk_size}"
    )

    print(
        f"Overlap: {chunk_overlap}"
    )

    print(
        f"Total Chunks: "
        f"{result['chunk_count']}"
    )

    for k in TOP_K_VALUES:
        recall = result["recall"][k]

        print(
            f"Recall@{k}: "
            f"{recall * 100:.2f}%"
        )

    mean_rank = (
        result["mean_first_relevant_rank"]
    )

    if mean_rank is None:
        print(
            "Mean First Relevant Rank: N/A"
        )
    else:
        print(
            "Mean First Relevant Rank: "
            f"{mean_rank:.2f}"
        )


def print_query_details(
    chunk_size: int,
    chunk_overlap: int,
    result,
):
    """
    Print per-query retrieval results.
    """

    print(
        "\nPER-QUERY RESULTS"
    )

    print(
        "-" * 100
    )

    for item in result["query_results"]:
        rank = item[
            "first_relevant_rank"
        ]

        rank_text = (
            str(rank)
            if rank is not None
            else "NOT FOUND"
        )

        score = item["top_score"]

        score_text = (
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        print(
            f"Query: "
            f"{item['query']}"
        )

        print(
            f"Expected: "
            f"{item['expected_source']}"
        )

        print(
            f"Top Source: "
            f"{item['top_source']}"
        )

        print(
            f"First Relevant Rank: "
            f"{rank_text}"
        )

        print(
            f"Top Similarity: "
            f"{score_text}"
        )

        print("-" * 100)


def print_comparison(results):
    """
    Print a final comparison of all configurations.
    """

    print(
        "\n"
        + "=" * 100
    )

    print(
        "CONFIGURATION COMPARISON"
    )

    print(
        "=" * 100
    )

    print(
        f"{'Config':<15}"
        f"{'Chunks':<10}"
        f"{'Recall@1':<12}"
        f"{'Recall@3':<12}"
        f"{'Recall@5':<12}"
        f"{'Mean Rank':<12}"
    )

    print("-" * 100)

    for config, result in results.items():
        chunk_size, overlap = config

        mean_rank = (
            result[
                "mean_first_relevant_rank"
            ]
        )

        mean_rank_text = (
            f"{mean_rank:.2f}"
            if mean_rank is not None
            else "N/A"
        )

        print(
            f"{chunk_size}/{overlap:<11}"
            f"{result['chunk_count']:<10}"
            f"{result['recall'][1] * 100:<12.2f}"
            f"{result['recall'][3] * 100:<12.2f}"
            f"{result['recall'][5] * 100:<12.2f}"
            f"{mean_rank_text:<12}"
        )


def main():
    """
    Run Phase 13 real-corpus retrieval evaluation.
    """

    print(
        "REAL-CORPUS TOKEN CHUNK RETRIEVAL "
        "EVALUATION - PHASE 13"
    )

    print("=" * 100)

    print(
        f"\nCorpus directory: "
        f"{CORPUS_DIR}"
    )

    print(
        f"Evaluation queries: "
        f"{len(EVALUATION_QUERIES)}"
    )

    print(
        "\nLoading corpus..."
    )

    documents = load_corpus()

    print(
        f"Loaded source pages: "
        f"{len(documents)}"
    )

    results = {}

    for chunk_size, chunk_overlap in CONFIGURATIONS:
        print(
            "\n"
            + "=" * 100
        )

        print(
            f"CONFIGURATION: "
            f"{chunk_size} / {chunk_overlap}"
        )

        print(
            "=" * 100
        )

        result = evaluate_configuration(
            documents=documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        results[
            (chunk_size, chunk_overlap)
        ] = result

        print_configuration_results(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            result=result,
        )

        print_query_details(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            result=result,
        )

    print_comparison(
        results
    )

    print(
        "\n"
        + "=" * 100
    )

    print(
        "PHASE 13 TOKEN CHUNK RETRIEVAL "
        "EVALUATION COMPLETED"
    )

    print(
        "=" * 100
    )


if __name__ == "__main__":
    main()