"""
Real-corpus pipeline + LLM response test for Phase 13.

Scope of this test:

    This test does NOT re-inspect the reranker (candidate pool,
    per-chunk reranker_score, hybrid vs. reranked ordering, etc.) —
    that was already validated separately in Phase 12.

    Instead, this test treats ``answer_question`` as a black box and
    checks the two things that actually matter to an end user:

        1. The final answer text (does it look grounded / correct /
           does it avoid hallucinating when the corpus has no answer).
        2. The cited sources (are they real chunks, is the count sane,
           do they plausibly support the answer).

Pipeline exercised:

    Query
      ↓
    answer_question()  [hybrid search → reranker → LLM → sources]
      ↓
    RAGResponse (answer + sources)

The output is written to:

    rag/tests/phase12/output/pipeline_llm_response_eval.txt

Run from the project root:

    llama-server `
      -m "D:\Program Files\AI_Model\reranker\bge-reranker-v2-m3-Q4_K_M.gguf" `
      --reranking `
      -c 2048 `
      --port 8081

    python -m rag.tests.phase12.test_pipeline_llm_response
"""

from contextlib import redirect_stdout
from pathlib import Path

from rag.core.rag_pipeline import answer_question


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "rag"
    / "tests"
    / "phase12"
    / "output"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "pipeline_llm_response_eval.txt"
)


# ---------------------------------------------------------------------------
# Evaluation configuration
# ---------------------------------------------------------------------------

# Reranker was already validated in Phase 12 — pick the one you're
# actually shipping to production and leave it fixed here so this
# test stays focused on the pipeline + LLM behavior only.
RERANKER = "bge"

TOP_K = 5
CANDIDATE_TOP_K = 10
SEMANTIC_TOP_K = 10
KEYWORD_TOP_K = 10
KEYWORD_ENGINE = "bm25"
SEMANTIC_WEIGHT = 0.8
KEYWORD_WEIGHT = 0.2

# Golden queries: real questions the corpus should be able to answer.
GOLDEN_QUERIES = [
    "ایا تا 48 ساعت مانده می توانم رزرو را در هتل برج العرب لغو کنم؟",
    "هتل عباسی چگونه ساخته شده است و شرایط لغو رزرو آن چیست؟"
    "هتل چمران در چه شهری قرار دارد؟ ",
    "امکانات هتل قصر طلایی چیست؟",
    "قوانین رزرو و لغو رزرو هتل پارسیان آزادی چیست؟",
    "صبحانه هتل چهار فصل باکو چه ساعتی سرو می‌شود و قوانین ورود و خروج آن چیست؟",
]
 
# Out-of-domain queries: nothing in the hotel corpus should answer
# these. The pipeline should not hallucinate a confident answer, and
# ideally should return zero (or clearly irrelevant) sources.
OUT_OF_DOMAIN_QUERIES = [
    "پایتخت فرانسه کجاست؟",
    "بهترین زبان برنامه‌نویسی برای یادگیری ماشین کدام است؟",
]

# Invalid-input cases: answer_question should raise ValueError, not
# crash with something else or silently return a bad response.
INVALID_INPUTS = [
    {"question": ""},
    {"question": "   "},
    {"question": "سلام", "top_k": 0},
    {"question": "سلام", "candidate_top_k": 3, "top_k": 5},
]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def print_response(question: str, response) -> None:
    """Print the pipeline's answer and cited sources for one query."""

    print(f"Question: {question}")
    print()

    print(f"Answer: {response.answer}")
    print()

    print(f"Source count: {len(response.sources)}")
    print()

    if not response.sources:
        print("(no sources cited)")
    else:
        for rank, source in enumerate(response.sources, start=1):
            print(f"Source Rank: {rank}")
            print(f"Chunk ID: {source.chunk_id}")
            print(f"Document ID: {source.document_id}")
            print(f"Source: {source.source}")
            print(f"Page: {source.page}")
            print("Content:")
            print(source.content)
            print("-" * 80)

    print()

    # -------------------------------------------------------------------
    # Basic sanity checks (printed, not asserted — for manual review)
    # -------------------------------------------------------------------

    print("SANITY CHECKS")
    print("-" * 80)

    print(f"Answer is non-empty: {bool(response.answer and response.answer.strip())}")
    print(f"Source count <= TOP_K: {len(response.sources) <= TOP_K}")

    source_ids = [s.chunk_id for s in response.sources]
    print(f"Source chunk IDs are unique (no duplicates): {len(source_ids) == len(set(source_ids))}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as output_file, redirect_stdout(output_file):

        print("Phase 13 - Pipeline + LLM Response Evaluation")
        print("=" * 80)
        print()
        print(f"Reranker (fixed, already validated separately): {RERANKER}")
        print(f"Top-K: {TOP_K}")
        print(f"Candidate Top-K: {CANDIDATE_TOP_K}")
        print(f"Keyword Engine: {KEYWORD_ENGINE}")
        print(f"Semantic / Keyword Weight: {SEMANTIC_WEIGHT} / {KEYWORD_WEIGHT}")
        print()
        print()

        # ---------------------------------------------------------------
        # Golden queries
        # ---------------------------------------------------------------

        print("#" * 80)
        print("GOLDEN QUERIES (corpus should answer these)")
        print("#" * 80)
        print()

        for query_number, question in enumerate(GOLDEN_QUERIES, start=1):
            print(f"--- Golden Query {query_number} ---")
            print()

            response = answer_question(
                question=question,
                top_k=TOP_K,
                candidate_top_k=CANDIDATE_TOP_K,
                semantic_top_k=SEMANTIC_TOP_K,
                keyword_top_k=KEYWORD_TOP_K,
                keyword_engine=KEYWORD_ENGINE,
                semantic_weight=SEMANTIC_WEIGHT,
                keyword_weight=KEYWORD_WEIGHT,
                reranker=RERANKER,
            )

            print_response(question, response)
            print()

        # ---------------------------------------------------------------
        # Out-of-domain queries
        # ---------------------------------------------------------------

        print("#" * 80)
        print("OUT-OF-DOMAIN QUERIES (corpus should NOT answer these)")
        print("#" * 80)
        print()
        print(
            "Review manually: the answer should decline / say it "
            "doesn't know, rather than confidently hallucinating."
        )
        print()

        for query_number, question in enumerate(OUT_OF_DOMAIN_QUERIES, start=1):
            print(f"--- Out-of-Domain Query {query_number} ---")
            print()

            response = answer_question(
                question=question,
                top_k=TOP_K,
                candidate_top_k=CANDIDATE_TOP_K,
                semantic_top_k=SEMANTIC_TOP_K,
                keyword_top_k=KEYWORD_TOP_K,
                keyword_engine=KEYWORD_ENGINE,
                semantic_weight=SEMANTIC_WEIGHT,
                keyword_weight=KEYWORD_WEIGHT,
                reranker=RERANKER,
            )

            print_response(question, response)
            print()

        # ---------------------------------------------------------------
        # Invalid input handling
        # ---------------------------------------------------------------

        print("#" * 80)
        print("INVALID INPUT HANDLING")
        print("#" * 80)
        print()

        for case_number, kwargs in enumerate(INVALID_INPUTS, start=1):
            print(f"--- Invalid Input Case {case_number} ---")
            print(f"Args: {kwargs}")

            call_kwargs = {
                "top_k": TOP_K,
                "candidate_top_k": CANDIDATE_TOP_K,
                "semantic_top_k": SEMANTIC_TOP_K,
                "keyword_top_k": KEYWORD_TOP_K,
                "keyword_engine": KEYWORD_ENGINE,
                "semantic_weight": SEMANTIC_WEIGHT,
                "keyword_weight": KEYWORD_WEIGHT,
                "reranker": RERANKER,
            }
            call_kwargs.update(kwargs)

            try:
                answer_question(**call_kwargs)
                print("Result: NO EXCEPTION RAISED  <-- unexpected, investigate")
            except ValueError as exc:
                print(f"Result: raised ValueError as expected -> {exc}")
            except Exception as exc:
                print(
                    f"Result: raised {type(exc).__name__} instead of "
                    f"ValueError  <-- unexpected, investigate -> {exc}"
                )

            print()

        # ---------------------------------------------------------------
        # Completed
        # ---------------------------------------------------------------

        print("=" * 80)
        print("Evaluation completed.")
        print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_evaluation()