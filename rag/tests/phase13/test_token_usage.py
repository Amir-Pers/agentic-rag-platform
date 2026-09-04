"""
Phase 13 - Manual RAG Token Usage Evaluation

Runs the 35 evaluation questions through the complete RAG pipeline,
once per reranker, and records prompt / completion / total token
usage for each run (instead of the final answer text).

The results are printed to the console and saved to:
    scripts/output/test_token_usage/

Usage from project root:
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

    python -m rag.tests.phase13.test_token_usage
"""

from pathlib import Path
from statistics import mean, median

from rag.core.rag_pipeline import answer_question
from rag.core.response_schemas import RAGTokenUsage


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TOP_K = 5
CANDIDATE_TOP_K = 10
SEMANTIC_TOP_K = 10
KEYWORD_TOP_K = 10

KEYWORD_ENGINE = "bm25"

SEMANTIC_WEIGHT = 0.8
KEYWORD_WEIGHT = 0.2

RERANKERS = [
    "none",
    "bge",
    "jina",
]

NUM_QUESTIONS = 5

OUTPUT_DIR = (
    Path(__file__).resolve().parents[0]
    / "output"
    / "test_token_usage"
)

OUTPUT_FILE = OUTPUT_DIR / "token_usage_results.txt"


# ---------------------------------------------------------------------------
# Evaluation questions
# ---------------------------------------------------------------------------
# Replace these with the exact first 5 questions from your existing
# response-time benchmark if the list below is different.
# ---------------------------------------------------------------------------

EVALUATION_QUESTIONS = [
    "آیا آوردن حیوانات خانگی به هتل داریوش مجاز است؟",
    "ساعت ورود و خروج  در هتل اسپیناس پالاس تهران چه ساعتی است و آیا امکان ورود زودتر از ساعت استاندارد وجود دارد؟",
    "فاصله هتل داریوش تا فرودگاه بین‌المللی کیش چند کیلومتر است؟",
    "ضلع شرقی هتل عباسی در چه سالی و چه امکاناتی در آن وجود دارد؟",
    "هتل درویشی به مهمانانی که سفر آنها جنبه تجاری یا زیارتی دارند چه خدماتی ارائه می دهد؟",
]



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_stats(values: list[int]) -> str:
    return (
        f"avg={mean(values):.2f}, "
        f"median={median(values):.2f}, "
        f"min={min(values)}, "
        f"max={max(values)}"
    )


def run_single_question(
    question: str,
    reranker: str,
) -> RAGTokenUsage | None:

    try:
        response = answer_question(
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

        return response.token_usage

    except Exception as exc:
        print(
            f"ERROR | reranker={reranker} | "
            f"question={question!r} | {exc}"
        )

        return None


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    questions = EVALUATION_QUESTIONS[:NUM_QUESTIONS]

    all_results: dict[str, list[RAGTokenUsage]] = {
        reranker: []
        for reranker in RERANKERS
    }

    lines: list[str] = []

    lines.append("=" * 80)
    lines.append("PHASE 13 - TOKEN USAGE BENCHMARK")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Questions: {len(questions)}")
    lines.append(f"Rerankers: {', '.join(RERANKERS)}")
    lines.append("")
    lines.append(
        "Metrics: input_tokens, output_tokens, total_tokens"
    )
    lines.append("")
    lines.append("=" * 80)

    print("=" * 80)
    print("PHASE 13 - TOKEN USAGE BENCHMARK")
    print("=" * 80)

    for reranker in RERANKERS:

        print(f"\n{'=' * 80}")
        print(f"RERANKER: {reranker}")
        print(f"{'=' * 80}")

        lines.append("")
        lines.append(f"RERANKER: {reranker}")
        lines.append("-" * 80)

        for index, question in enumerate(questions, start=1):

            print(
                f"\n[{reranker}] "
                f"Question {index}/{len(questions)}"
            )
            print(f"Question: {question}")

            usage = run_single_question(
                question=question,
                reranker=reranker,
            )

            if usage is None:
                print("Token usage: FAILED")

                lines.append(
                    f"{index}. FAILED | {question}"
                )

                continue

            all_results[reranker].append(usage)

            print(
                f"Input={usage.input_tokens} | "
                f"Output={usage.output_tokens} | "
                f"Total={usage.total_tokens}"
            )

            lines.append(
                f"{index}. "
                f"input={usage.input_tokens}, "
                f"output={usage.output_tokens}, "
                f"total={usage.total_tokens} | "
                f"{question}"
            )

        # -------------------------------------------------------------------
        # Summary
        # -------------------------------------------------------------------

        results = all_results[reranker]

        if not results:
            lines.append("")
            lines.append("No successful results.")
            continue

        input_values = [
            item.input_tokens
            for item in results
        ]

        output_values = [
            item.output_tokens
            for item in results
        ]

        total_values = [
            item.total_tokens
            for item in results
        ]

        summary = [
            "",
            "SUMMARY",
            f"Successful runs: {len(results)}/{len(questions)}",
            "",
            f"Input tokens : {format_stats(input_values)}",
            f"Output tokens: {format_stats(output_values)}",
            f"Total tokens : {format_stats(total_values)}",
        ]

        lines.extend(summary)

        print("\nSUMMARY")
        print(f"Successful runs: {len(results)}/{len(questions)}")
        print(
            f"Input tokens : {format_stats(input_values)}"
        )
        print(
            f"Output tokens: {format_stats(output_values)}"
        )
        print(
            f"Total tokens : {format_stats(total_values)}"
        )

    # -----------------------------------------------------------------------
    # Final comparison
    # -----------------------------------------------------------------------

    lines.append("")
    lines.append("=" * 80)
    lines.append("FINAL COMPARISON")
    lines.append("=" * 80)

    print("\n" + "=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)

    for reranker in RERANKERS:

        results = all_results[reranker]

        if not results:
            continue

        avg_input = mean(
            item.input_tokens
            for item in results
        )

        avg_output = mean(
            item.output_tokens
            for item in results
        )

        avg_total = mean(
            item.total_tokens
            for item in results
        )

        line = (
            f"{reranker:>5} | "
            f"avg input={avg_input:.2f} | "
            f"avg output={avg_output:.2f} | "
            f"avg total={avg_total:.2f}"
        )

        print(line)
        lines.append(line)

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print(f"Results saved to: {OUTPUT_FILE}")
    print("=" * 80)


if __name__ == "__main__":
    main()