"""
Phase 13 - RAG Retrieval Parameter Tuning

Evaluates different Top-K and hybrid-search weight configurations
using the BGE reranker.

Configurations:
    Top-K: 5, 8, 10
    Semantic/Keyword weights:
        0.8 / 0.2
        0.7 / 0.3
        0.6 / 0.4

Total runs:
    3 Top-K values
    x 3 weight configurations
    x 5 questions
    = 45 runs

The final LLM answers are printed and saved for manual comparison.

Usage from project root:
    llama-server `
      -m "D:\Program Files\AI_Model\reranker\bge-reranker-v2-m3-Q4_K_M.gguf" `
      --reranking `
      -c 2048 `
      --port 8081

    python -m rag.tests.phase13.test_retrieval_tuning
"""

from datetime import datetime
from pathlib import Path

from rag.core.rag_pipeline import answer_question


# -----------------------------------------------------------------------------
# Evaluation Questions
# -----------------------------------------------------------------------------

EVALUATION_QUESTIONS: dict[int, str] = {
    1: "امکانات کامل اتاق‌های VIP در هتل داریوش کیش و هتل عباسی اصفهان چه تفاوت‌هایی دارند؟",
    2: "شرایط استعمال دخانیات در هتل‌های اسپیناس پالاس و پارسیان آزادی تهران چیست؟",
    3: "شرایط ورود و خروج دو هتل درویشی و قصر طلایی مشهد چه تفاوت هایی دارند؟",
    4: "کدام هتل‌ها در شهر مشهد قرار دارند و به‌ترتیب هر کدام چند طبقه دارند؟",
    5: "هتل هیلتون استانبول قدیمی تر است یا هتل فور سیزنز باکو؟",
}


# -----------------------------------------------------------------------------
# Tuning Parameters
# -----------------------------------------------------------------------------

TOP_K_VALUES = [5, 8, 10]

HYBRID_WEIGHTS = [
    (0.8, 0.2),
    (0.7, 0.3),
    (0.6, 0.4),
]


# -----------------------------------------------------------------------------
# Fixed RAG Configuration
# -----------------------------------------------------------------------------

CANDIDATE_TOP_K = 10
SEMANTIC_TOP_K = 10
KEYWORD_TOP_K = 10

KEYWORD_ENGINE = "bm25"

RERANKER_ENGINE = "bge"


# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------

OUTPUT_DIR = (
    Path(__file__).resolve().parents[0]
    / "phase13"
    / "output"
    / "test_retrieval_tuning"
)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def run_configuration(
    top_k: int,
    semantic_weight: float,
    keyword_weight: float,
    question_id: int,
    question: str,
) -> str:

    try:
        response = answer_question(
            question=question,
            top_k=top_k,
            candidate_top_k=CANDIDATE_TOP_K,
            semantic_top_k=SEMANTIC_TOP_K,
            keyword_top_k=KEYWORD_TOP_K,
            keyword_engine=KEYWORD_ENGINE,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            reranker=RERANKER_ENGINE,
        )

        return response.answer

    except Exception as exc:
        return (
            f"[ERROR] {type(exc).__name__}: {exc}"
        )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def run_tuning_evaluation() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_file = (
        OUTPUT_DIR
        / f"retrieval_tuning_{timestamp}.txt"
    )

    lines: list[str] = []

    total_configurations = (
        len(TOP_K_VALUES)
        * len(HYBRID_WEIGHTS)
    )

    total_runs = (
        total_configurations
        * len(EVALUATION_QUESTIONS)
    )

    # -------------------------------------------------------------------------
    # Header
    # -------------------------------------------------------------------------

    header = [
        "=" * 80,
        "PHASE 13 - RAG RETRIEVAL PARAMETER TUNING",
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 80,
        "",
        f"Questions: {len(EVALUATION_QUESTIONS)}",
        f"Top-K values: {TOP_K_VALUES}",
        "Hybrid weights: 0.8/0.2, 0.7/0.3, 0.6/0.4",
        f"Reranker: {RERANKER_ENGINE}",
        f"Total configurations: {total_configurations}",
        f"Total runs: {total_runs}",
        "",
        "=" * 80,
    ]

    lines.extend(header)

    print("\n".join(header))

    run_number = 0

    # -------------------------------------------------------------------------
    # Run all configurations
    # -------------------------------------------------------------------------

    for top_k in TOP_K_VALUES:

        for semantic_weight, keyword_weight in HYBRID_WEIGHTS:

            configuration_name = (
                f"Top-K={top_k} | "
                f"Semantic={semantic_weight} | "
                f"Keyword={keyword_weight} | "
                f"Reranker={RERANKER_ENGINE}"
            )

            print()
            print("=" * 80)
            print(configuration_name)
            print("=" * 80)

            lines.append("")
            lines.append("=" * 80)
            lines.append(configuration_name)
            lines.append("=" * 80)

            for question_id, question in EVALUATION_QUESTIONS.items():

                run_number += 1

                print()
                print(
                    f"[RUN {run_number}/{total_runs}] "
                    f"QUESTION {question_id}"
                )
                print(question)
                print()

                answer = run_configuration(
                    top_k=top_k,
                    semantic_weight=semantic_weight,
                    keyword_weight=keyword_weight,
                    question_id=question_id,
                    question=question,
                )

                print("ANSWER:")
                print(answer)

                # -------------------------------------------------------------
                # Save result
                # -------------------------------------------------------------

                lines.append("")
                lines.append(
                    f"QUESTION {question_id}"
                )
                lines.append("-" * 80)
                lines.append(question)
                lines.append("")
                lines.append("ANSWER:")
                lines.append(answer)
                lines.append("")

    # -------------------------------------------------------------------------
    # Footer
    # -------------------------------------------------------------------------

    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF RETRIEVAL PARAMETER TUNING")
    lines.append("=" * 80)

    output_file.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print()
    print("=" * 80)
    print("Tuning evaluation completed.")
    print(f"Output saved to:")
    print(output_file)
    print("=" * 80)


if __name__ == "__main__":
    run_tuning_evaluation()