"""
Phase 13 - RAG Response Time Evaluation

Runs the first 10 evaluation questions through the complete RAG pipeline
using three reranker configurations:

    - none
    - bge
    - jina

For each question and reranker, the complete end-to-end RAG response time
is measured:

    Question
        ↓
    Hybrid Retrieval
        ↓
    Reranker
        ↓
    Context Building
        ↓
    Qwen3-8B
        ↓
    Source Mapping
        ↓
    RAGResponse

Results are printed to the console and saved to:
    scripts/output/test_response_time/

Usage from project root:

    # BGE reranker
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

    python -m rag.tests.phase13.test_response_time

Note:
    The Jina reranker must be configured/running according to the
    existing reranker implementation before running this test.
"""

from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from rag.core.rag_pipeline import answer_question


# -----------------------------------------------------------------------------
# Evaluation Questions
# -----------------------------------------------------------------------------

EVALUATION_QUESTIONS: dict[int, str] = {
    1: "آیا آوردن حیوانات خانگی به هتل داریوش مجاز است؟",
    2: "ساعت ورود و خروج  در هتل اسپیناس پالاس تهران چه ساعتی است و آیا امکان ورود زودتر از ساعت استاندارد وجود دارد؟",
    3: "فاصله هتل داریوش تا فرودگاه بین‌المللی کیش چند کیلومتر است؟",
    4: "ضلع شرقی هتل عباسی در چه سالی و چه امکاناتی در آن وجود دارد؟",
    5: "هتل درویشی به مهمانانی که سفر آنها جنبه تجاری یا زیارتی دارند چه خدماتی ارائه می دهد؟",
    6: "هتل چمران شیراز در چه تاریخی افتتاح شد؟",
    7: "لغو رزرو در هتل درویشی چگونه است؟",
    8: "تعداد طبقات و مجموع اتاق‌های هتل چمران شیراز چقدر است؟",
    9: "در هتل فور سیزنز باکو به چه رستوران وکافه هایی دسترسی داریم و اینکه شرایط صبحانه این هتل چیست؟",
    10: "مقایسه قوانین کنسلی رزرو بین هتل قصر طلایی مشهد و هتل پارسیان آزادی تهران در صورت اعلام ۷۲ ساعت قبل از ورود چگونه است؟",
}


# -----------------------------------------------------------------------------
# RAG Configuration
# -----------------------------------------------------------------------------

TOP_K = 5
CANDIDATE_TOP_K = 10
SEMANTIC_TOP_K = 10
KEYWORD_TOP_K = 10

KEYWORD_ENGINE = "bm25"

SEMANTIC_WEIGHT = 0.8
KEYWORD_WEIGHT = 0.2


# -----------------------------------------------------------------------------
# Reranker Configurations
# -----------------------------------------------------------------------------

RERANKERS = (
    "none",
    "bge",
    "jina",
)


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------

OUTPUT_DIR = (
    Path(__file__).parent
    / "output"
    / "test_response_time"
)


# -----------------------------------------------------------------------------
# Benchmark
# -----------------------------------------------------------------------------

def run_benchmark(
    question_id: int,
    question: str,
    reranker: str,
) -> float | None:
    """
    Run one complete RAG request and measure end-to-end response time.

    Returns:
        Response time in seconds.
        None if the RAG request fails.
    """

    start_time = perf_counter()

    try:
        answer_question(
            question=question,
            top_k=TOP_K,
            candidate_top_k=CANDIDATE_TOP_K,
            semantic_top_k=SEMANTIC_TOP_K,
            keyword_top_k=KEYWORD_TOP_K,
            keyword_engine=KEYWORD_ENGINE,
            semantic_weight=SEMANTIC_WEIGHT,
            keyword_weight=KEYWORD_WEIGHT,
            reranker=reranker,
        )

    except Exception as exc:
        elapsed = perf_counter() - start_time

        print(
            f"[ERROR] Question {question_id} | "
            f"Reranker={reranker} | "
            f"{type(exc).__name__}: {exc}"
        )

        return None

    elapsed = perf_counter() - start_time

    return elapsed


# -----------------------------------------------------------------------------
# Main Evaluation
# -----------------------------------------------------------------------------

def run_response_time_evaluation() -> None:
    """
    Run the first 10 questions using all configured rerankers.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_file = (
        OUTPUT_DIR
        / f"response_time_{timestamp}.txt"
    )

    lines: list[str] = []

    lines.append("=" * 80)
    lines.append(
        "PHASE 13 - RAG RESPONSE TIME EVALUATION"
    )
    lines.append(
        f"Timestamp: "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    lines.append("=" * 80)
    lines.append("")

    lines.append(
        f"Questions: {len(EVALUATION_QUESTIONS)}"
    )
    lines.append(
        f"Rerankers: {', '.join(RERANKERS)}"
    )
    lines.append(
        f"Total planned runs: "
        f"{len(EVALUATION_QUESTIONS) * len(RERANKERS)}"
    )
    lines.append("")

    # Store response times by reranker.
    results: dict[str, list[float]] = {
        reranker: []
        for reranker in RERANKERS
    }

    total_questions = len(EVALUATION_QUESTIONS)

    # -------------------------------------------------------------------------
    # Run all questions
    # -------------------------------------------------------------------------

    for reranker in RERANKERS:

        print()
        print("=" * 80)
        print(f"RERANKER: {reranker}")
        print("=" * 80)

        lines.append("=" * 80)
        lines.append(
            f"RERANKER: {reranker}"
        )
        lines.append("=" * 80)
        lines.append("")

        for question_id, question in EVALUATION_QUESTIONS.items():

            print(
                f"[{question_id}/{total_questions}] "
                f"Running..."
            )

            elapsed = run_benchmark(
                question_id=question_id,
                question=question,
                reranker=reranker,
            )

            if elapsed is None:
                print("    FAILED")

                lines.append(
                    f"Question {question_id}: FAILED"
                )
                lines.append(
                    f"Question: {question}"
                )
                lines.append("")

                continue

            results[reranker].append(elapsed)

            print(
                f"    Response time: "
                f"{elapsed:.3f} seconds"
            )

            lines.append(
                f"Question {question_id}: "
                f"{elapsed:.3f} seconds"
            )
            lines.append(
                f"Question: {question}"
            )
            lines.append("")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    print()
    print("=" * 80)
    print("RESPONSE TIME SUMMARY")
    print("=" * 80)

    lines.append("=" * 80)
    lines.append("RESPONSE TIME SUMMARY")
    lines.append("=" * 80)
    lines.append("")

    for reranker in RERANKERS:

        times = results[reranker]

        if not times:
            print(
                f"{reranker}: No successful runs"
            )

            lines.append(
                f"{reranker}: No successful runs"
            )
            lines.append("")

            continue

        average = mean(times)
        median_time = median(times)
        minimum = min(times)
        maximum = max(times)

        print()
        print(f"Reranker: {reranker}")
        print(
            f"  Successful runs: {len(times)}"
        )
        print(
            f"  Average:         {average:.3f} s"
        )
        print(
            f"  Median:          {median_time:.3f} s"
        )
        print(
            f"  Minimum:         {minimum:.3f} s"
        )
        print(
            f"  Maximum:         {maximum:.3f} s"
        )

        lines.append(
            f"Reranker: {reranker}"
        )
        lines.append(
            f"Successful runs: {len(times)}"
        )
        lines.append(
            f"Average: {average:.3f} seconds"
        )
        lines.append(
            f"Median: {median_time:.3f} seconds"
        )
        lines.append(
            f"Minimum: {minimum:.3f} seconds"
        )
        lines.append(
            f"Maximum: {maximum:.3f} seconds"
        )
        lines.append("")

    # -------------------------------------------------------------------------
    # Comparison
    # -------------------------------------------------------------------------

    lines.append("=" * 80)
    lines.append("RERANKER COMPARISON")
    lines.append("=" * 80)
    lines.append("")

    print()
    print("=" * 80)
    print("RERANKER COMPARISON")
    print("=" * 80)

    for reranker in RERANKERS:

        times = results[reranker]

        if not times:
            continue

        average = mean(times)

        print(
            f"{reranker:<10} "
            f"Average: {average:.3f} seconds"
        )

        lines.append(
            f"{reranker:<10} "
            f"Average: {average:.3f} seconds"
        )

    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF RESPONSE TIME EVALUATION")
    lines.append("=" * 80)

    output_file.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("Evaluation completed.")
    print("Output saved to:")
    print(output_file)
    print("=" * 80)


# -----------------------------------------------------------------------------
# Entry Point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    run_response_time_evaluation()