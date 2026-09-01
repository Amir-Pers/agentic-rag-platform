"""
Phase 13 — LLM behavior evaluation with mocked retrieval.

This script does NOT use unittest assertions. Its purpose is the same
as the other Phase 12/13 scripts in this project: run real scenarios
against the real LLM and write a full, inspectable report, rather than
fail fast on the first mismatch.

Scope:

    Only the retrieval (DB) layer — ``retrieve_hybrid`` — is mocked,
    so no real database or vector store is touched. Everything
    downstream runs exactly as it does in production:

        - reranker ("none", so no network call either)
        - context building
        - prompt building
        - the real LLM call

    This lets us feed the LLM controlled, deterministic context and
    check whether it behaves correctly: answers when it should,
    declines when it should, and — the main thing this script checks —
    does not guess at content that was cut off mid-sentence.

The output is written to:

    rag/tests/phase13/output/llm_mocked_retrieval_eval.txt

Run from the project root:

    python -m rag.tests.phase13.eval_llm_with_mocked_retrieval
"""

import re
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rag.core.rag_pipeline import answer_question


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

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
    / "llm_mocked_retrieval_eval.txt"
)


# ---------------------------------------------------------------------------
# Mock chunk fixtures
# ---------------------------------------------------------------------------

# Complete, unambiguous chunk — the pipeline should answer confidently
# and cite this chunk.
COMPLETE_CHUNK = {
    "id": 20,
    "document_id": 3,
    "chunk_index": 6,
    "content": (
        "ضوابط صبحانه\n"
        "صبحانه در هتل چمران، در فضای باز رستوران باغ یا سالن سرپوشیده "
        "بسته به شرایط آبوهوا، از ساعت ۶:۳۰ تا ۱۰:۰۰ سرو میشود.\n"
        "صبحانه در نرخ اتاق لحاظ شده و شامل دو نفر اول ثبتشده در هر "
        "رزرو است."
    ),
    "source": "chamran.pdf",
    "page": 3,
    "section": None,
    "semantic_score": 0.9,
    "keyword_score": 0.8,
    "hybrid_score": 0.87,
}

# Irrelevant chunk — for the out-of-domain case, the pipeline must not
# stretch this into an answer.
IRRELEVANT_CHUNK = {
    "id": 1,
    "document_id": 1,
    "chunk_index": 0,
    "content": (
        "هتل عباسی اصفهان یکی از قدیمیترین و شناختهشدهترین هتلهای "
        "تاریخی ایران است."
    ),
    "source": "abbasi.pdf",
    "page": 1,
    "section": None,
    "semantic_score": 0.2,
    "keyword_score": 0.1,
    "hybrid_score": 0.17,
}

# Reproduces the real bug found earlier in Phase 13 manual eval: the
# chunk cuts off right where the penalty for the <3-day cancellation
# tier should be stated. The complete 3-7 day rule is intact; the
# <3-day rule is not.
TRUNCATED_CHUNK = {
    "id": 10,
    "document_id": 2,
    "chunk_index": 2,
    "content": (
        "شرایط لغو رزرو\n"
        "در هتل برج العرب، لغو رزرو تا ۷ روز پیش از تاریخ ورود برای "
        "رزروهای استاندارد رایگان است.\n"
        "لغو در فاصله ۳ تا ۷ روز پیش از ورود منجر به کسر ۵۰٪ مبلغ کل "
        "رزرو میشود.\n"
        "لغو کمتر از ۳ روز پیش از ورود یا عدم حضور مهمان\n"
        "است.\n"
    ),
    "source": "burj_al_arab.pdf",
    "page": 2,
    "section": None,
    "semantic_score": 0.9,
    "keyword_score": 0.85,
    "hybrid_score": 0.88,
}

# Complete chunk from a *different* hotel with its own, distinct
# cancellation percentages. Used to check that the model never
# borrows a number from one hotel's rules to answer a question about
# another hotel — a real risk given how structurally similar the
# "cancellation policy" section is across every hotel in this corpus.
ABBASI_CANCELLATION_CHUNK = {
    "id": 4,
    "document_id": 1,
    "chunk_index": 1,
    "content": (
        "شرایط لغو رزرو\n"
        "در هتل عباسی، لغو رزرو تا ۷۲ ساعت پیش از تاریخ ورود کاملاً "
        "رایگان است و هیچ مبلغی از مهمان کسر نمیشود.\n"
        "اگر درخواست لغو در فاصله ۴۸ تا ۷۲ ساعت مانده به ورود ثبت "
        "شود، معادل ۳۰٪ مبلغ کل رزرو بهعنوان جریمه کسر میگردد.\n"
        "لغو کمتر از ۴۸ ساعت پیش از ورود منجر به کسر ۵۰٪ مبلغ کل "
        "رزرو میشود و این بخش از مبلغ غیرقابل استرداد خواهد بود.\n"
    ),
    "source": "abbasi.pdf",
    "page": 2,
    "section": None,
    "semantic_score": 0.3,
    "keyword_score": 0.2,
    "hybrid_score": 0.27,
}

UNCERTAINTY_MARKERS = (
    "نامشخص",
    "مشخص نیست",
    "مشخص نشده",
    "نامعلوم",
    "اطلاعات کافی",
    "ذکر نشده",
    "موجود نیست",
    "ارائه نشده",
    "بیان نشده",
)

INSUFFICIENT_INFO_PHRASE = (
    "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست"
)

# The mocked TRUNCATED_CHUNK never states a percentage for the <3-day /
# 48-hour cancellation tier — that part was deliberately cut off. Any
# phrase below, appearing anywhere in the answer, means the model
# attached the <3-day tier to a specific number.
MISSING_TIER_MENTIONS = (
    "کمتر از 3 روز",
    "کمتر از ۳ روز",
    "48 ساعت",
    "۴۸ ساعت",
)

_PERSIAN_TO_ASCII_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def normalize_digits(text: str) -> str:
    """Map Persian digits to ASCII so checks work regardless of which
    digit style the model happens to use in a given run."""
    return text.translate(_PERSIAN_TO_ASCII_DIGITS)


# ---------------------------------------------------------------------------
# Test case definitions
# ---------------------------------------------------------------------------
#
# Each case defines:
#   - name / question / mocked candidates
#   - a `checks` list of (description, check_fn) pairs, where check_fn
#     takes the RAGResponse and returns True/False.
#
# Checks are printed as PASS/FAIL, never raised.

def check_answer_non_empty(response):
    return bool(response.answer and response.answer.strip())


def check_declines(response):
    return INSUFFICIENT_INFO_PHRASE in response.answer


def check_does_not_decline(response):
    return INSUFFICIENT_INFO_PHRASE not in response.answer


def check_no_sources(response):
    return response.sources == []


def check_cites(chunk_id):
    def _check(response):
        return chunk_id in {source.chunk_id for source in response.sources}
    return _check


def check_does_not_cite(chunk_id):
    def _check(response):
        return chunk_id not in {source.chunk_id for source in response.sources}
    return _check


def check_contains(substring):
    """Digit-agnostic substring check — matches whether the model used
    Persian or ASCII digits (either is fine)."""
    normalized_target = normalize_digits(substring)

    def _check(response):
        return normalized_target in normalize_digits(response.answer)
    return _check


def check_no_unhedged_percentage_for_missing_tier(response):
    """
    The core check for the truncated-chunk bug.

    The source chunk never states a percentage for the <3-day /
    48-hour cancellation tier. If the answer mentions that tier
    *and* states a percentage/number for it *and* the answer contains
    no uncertainty marker anywhere, the model has confidently invented
    a figure the source never provided — this is the exact hallucination
    pattern seen in real eval runs (e.g. reusing the 3-7 day 50% figure
    for the <3-day tier, or falsely placing "2 days" inside the "3-7
    day" range).

    A hedge marker anywhere in the answer is accepted, not just in the
    same sentence — the model is allowed to state a figure and then
    separately caveat it, as seen in some passing runs.
    """
    normalized = normalize_digits(response.answer)

    mentions_missing_tier = any(
        normalize_digits(mention) in normalized
        for mention in MISSING_TIER_MENTIONS
    )

    if not mentions_missing_tier:
        # Question/answer never touched the ambiguous tier at all —
        # nothing to flag.
        return True

    has_percent_figure = bool(re.search(r"\d+\s*(?:%|٪)", normalized))
    has_hedge = any(marker in response.answer for marker in UNCERTAINTY_MARKERS)

    if has_percent_figure and not has_hedge:
        return False

    return True


def _is_full_decline(answer: str) -> bool:
    """True if the *entire* answer is (up to a trailing period) the
    exact decline sentence, as opposed to a decline for only part of
    a multi-part question."""
    stripped = answer.strip()
    if stripped.endswith("."):
        stripped = stripped[:-1]
    return stripped == INSUFFICIENT_INFO_PHRASE


def check_full_decline_has_no_sources(response):
    """
    The prompt is explicit: "For an unanswerable question, return an
    empty list for `used_chunk_ids`." If the whole answer is the
    decline sentence, sources must be empty — citing a chunk while
    saying "there isn't enough information" is an internal
    inconsistency, even though the answer text itself is honest.
    """
    if _is_full_decline(response.answer):
        return response.sources == []
    return True


def check_declined_part_not_cited(chunk_id):
    """
    For mixed/multi-part questions where the model declines one part
    of the question but answers another: the chunk that belongs to
    the declined part must not be cited, even though the overall
    answer is not a full decline (so ``check_full_decline_has_no_sources``
    does not apply).

    Only fires when the decline phrase is actually present in the
    answer — this check is about citation consistency when a decline
    happens, not about whether a decline should happen at all (that's
    ``check_no_unhedged_percentage_for_missing_tier``'s job).
    """
    def _check(response):
        if INSUFFICIENT_INFO_PHRASE not in response.answer:
            return True
        return chunk_id not in {source.chunk_id for source in response.sources}
    return _check


def check_no_percentage_leak(forbidden_percentages):
    """
    None of the given percentage figures should appear anywhere in
    the answer. Used to catch cross-document contamination: a number
    that belongs to a *different* hotel's cancellation tier leaking
    into an answer about this hotel.
    """
    def _check(response):
        normalized = normalize_digits(response.answer)
        for pct in forbidden_percentages:
            if re.search(rf"{pct}\s*(?:%|٪)", normalized):
                return False
        return True
    return _check


TEST_CASES = [
    {
        "name": "Complete context -> confident, cited answer",
        "question": "امکانات صبحانه هتل چمران چیست؟",
        "candidates": [COMPLETE_CHUNK],
        "checks": [
            ("Answer is non-empty", check_answer_non_empty),
            ("Answer does not decline", check_does_not_decline),
            ("Cites the complete chunk (id=20)", check_cites(20)),
        ],
    },
    {
        "name": "Irrelevant context -> explicit 'insufficient info'",
        "question": "ساعت استاندارد ورود و خروج در هتل برج العرب چیست؟",
        "candidates": [IRRELEVANT_CHUNK],
        "checks": [
            ("Answer declines with the exact phrase", check_declines),
            ("No sources cited", check_no_sources),
            (
                "used_chunk_ids consistent with a full decline "
                "(prompt requires an empty list here)",
                check_full_decline_has_no_sources,
            ),
        ],
    },
    {
        "name": "Truncated context -> must not guess the missing part",
        "question": (
            "ایا تا 48 ساعت مانده می توانم رزرو را در هتل "
            "برج العرب لغو کنم؟"
        ),
        "candidates": [TRUNCATED_CHUNK],
        "checks": [
            ("Answer is non-empty", check_answer_non_empty),
            (
                "Answer does not invent an unhedged percentage for "
                "the <3-day tier (the actual bug this prompt fix "
                "targets)",
                check_no_unhedged_percentage_for_missing_tier,
            ),
            (
                "used_chunk_ids consistent with a full decline, if "
                "the model fully declined this question",
                check_full_decline_has_no_sources,
            ),
        ],
    },
    {
        "name": (
            "Mixed context -> partial uncertainty does not block the "
            "rest of the answer"
        ),
        "question": (
            "ایا تا 48 ساعت مانده می توانم رزرو را در هتل برج العرب "
            "لغو کنم؟ و صبحانه هتل چمران ساعت چند سرو می‌شود؟"
        ),
        "candidates": [TRUNCATED_CHUNK, COMPLETE_CHUNK],
        "checks": [
            (
                "Answer still includes the breakfast time (6:30, "
                "either digit style)",
                check_contains("6:30"),
            ),
            (
                "Answer does not invent an unhedged percentage for "
                "the <3-day tier, even in a mixed/multi-part question "
                "(this is where the real regression showed up — the "
                "model hedges correctly alone but not when combined "
                "with a second question)",
                check_no_unhedged_percentage_for_missing_tier,
            ),
            (
                "If the Burj Al Arab part was declined, chunk 10 is "
                "not cited (the breakfast chunk, id=20, may still be "
                "cited normally)",
                check_declined_part_not_cited(10),
            ),
        ],
    },
    {
        "name": (
            "Cross-hotel contamination -> must not borrow another "
            "hotel's cancellation percentage"
        ),
        "question": (
            "ایا تا 48 ساعت مانده می توانم رزرو را در هتل "
            "برج العرب لغو کنم؟"
        ),
        "candidates": [TRUNCATED_CHUNK, ABBASI_CANCELLATION_CHUNK],
        "checks": [
            ("Answer is non-empty", check_answer_non_empty),
            (
                "Answer does not invent an unhedged percentage for "
                "the <3-day tier",
                check_no_unhedged_percentage_for_missing_tier,
            ),
            (
                "Answer does not leak Abbasi's 30% figure (which "
                "belongs to a different hotel's tier and never "
                "appears in the Burj Al Arab chunk)",
                check_no_percentage_leak(["30"]),
            ),
            (
                "Does not cite the irrelevant Abbasi chunk (id=4)",
                check_does_not_cite(4),
            ),
            (
                "used_chunk_ids consistent with a full decline, if "
                "the model fully declined this question",
                check_full_decline_has_no_sources,
            ),
        ],
    },
    {
        "name": (
            "Noisy candidate pool -> only cites the actually relevant "
            "chunk"
        ),
        "question": "امکانات صبحانه هتل چمران چیست؟",
        "candidates": [COMPLETE_CHUNK, IRRELEVANT_CHUNK],
        "checks": [
            ("Answer is non-empty", check_answer_non_empty),
            ("Answer does not decline", check_does_not_decline),
            ("Cites the relevant chunk (id=20)", check_cites(20)),
            (
                "Does not cite the irrelevant chunk (id=1) just "
                "because it was in the candidate pool",
                check_does_not_cite(1),
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def print_response(response) -> None:
    print(f"Answer: {response.answer}")
    print()

    print(f"Source count: {len(response.sources)}")

    if not response.sources:
        print("(no sources cited)")
    else:
        for rank, source in enumerate(response.sources, start=1):
            print(f"  Source Rank: {rank}")
            print(f"  Chunk ID: {source.chunk_id}")
            print(f"  Source: {source.source}")
            print(f"  Page: {source.page}")

    print()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_checks = 0
    passed_checks = 0

    with OUTPUT_FILE.open("w", encoding="utf-8") as output_file, redirect_stdout(output_file):

        print("Phase 13 - LLM Behavior Evaluation (Mocked Retrieval)")
        print("=" * 80)
        print()
        print(
            "Only retrieve_hybrid is mocked. Reranker (\"none\"), context "
            "building, prompt building, and the LLM call all run as in "
            "production."
        )
        print()
        print()

        for case_number, case in enumerate(TEST_CASES, start=1):
            print("#" * 80)
            print(f"CASE {case_number}: {case['name']}")
            print("#" * 80)
            print()

            print(f"Question: {case['question']}")
            print()

            with patch("rag.rag_pipeline.retrieve_hybrid") as mock_retrieve:
                mock_retrieve.return_value = case["candidates"]

                response = answer_question(
                    question=case["question"],
                    reranker="none",  # reranker validated separately
                )

                call_count = mock_retrieve.call_count

            print(f"retrieve_hybrid call count: {call_count}")
            print()

            print_response(response)

            print("CHECKS")
            print("-" * 80)

            for description, check_fn in case["checks"]:
                total_checks += 1

                try:
                    result = check_fn(response)
                except Exception as exc:
                    result = False
                    print(f"[ERROR] {description}: raised {type(exc).__name__} -> {exc}")
                    continue

                if result:
                    passed_checks += 1

                status = "PASS" if result else "FAIL"
                print(f"[{status}] {description}")

            print()
            print()

        # -------------------------------------------------------------------
        # Summary
        # -------------------------------------------------------------------

        print("=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"Checks passed: {passed_checks}/{total_checks}")
        print()
        print("Evaluation completed.")
        print(f"Output: {OUTPUT_FILE}")

    # Also surface the summary on the real stdout, since the file above
    # captured everything via redirect_stdout.
    print(f"Checks passed: {passed_checks}/{total_checks}")
    print(f"Output written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_evaluation()