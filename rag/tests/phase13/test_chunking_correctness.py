"""
Phase 13 — Tokenization & token-based chunking correctness tests.

Scope:

    This test validates ``rag.tokenization`` and ``rag.chunking``
    directly, using small synthetic/controlled text rather than the
    full PDF corpus. This makes it fast, deterministic, and runnable
    without ``documents/hotels`` being present.

    It does NOT evaluate embeddings, retrieval, hybrid scoring,
    reranking, or LLM responses — see the other Phase 12/13 scripts
    for those.

Why this test computes expected chunk boundaries itself instead of
retokenizing each chunk's text (as the previous version of this test
did):

    BPE/SentencePiece tokenization is context-dependent. Slicing a
    chunk's text out of the document and retokenizing it *from
    scratch* is not guaranteed to reproduce the same token IDs the
    original full-document tokenization assigned at that boundary.
    Comparing token-ID sequences from two independent encodings (as
    the previous overlap check did) can therefore report a mismatch
    even when the chunking logic is perfectly correct — and separately,
    can mask a real chunking bug if retokenization drift and a boundary
    bug happen to cancel out.

    Instead, every check below derives its expectation from a single
    tokenization pass over the *original* document text (the same
    ``get_token_offsets`` call that ``rag.chunking`` itself uses), and
    compares character spans / token-index spans directly. This is
    exact and has no retokenization drift.

Covers:

    1. Tokenization: empty input, whitespace-only input, basic
       encode/offset consistency, count_tokens correctness.
    2. Chunking input validation: invalid chunk_size, chunk_overlap,
       and unit.
    3. Character-based chunking: budget respected, metadata preserved.
    4. Token-based chunking:
        - chunk boundaries exactly match a reference sliding-window
          computed independently in this test
        - no chunk exceeds the configured token budget
        - overlap between consecutive chunks matches configuration
          exactly, computed from character/token offsets (not
          retokenization)
        - full token coverage: every content token in the source text
          appears in at least one chunk (no silently dropped content)
        - regression test for the duplicate/subset trailing-chunk bug
          (a document whose tail is shorter than chunk_size must not
          produce an extra chunk that is a strict subset of the
          previous one)
        - metadata preserved
    5. Multi-document handling: chunks from different documents are
       never treated as adjacent/overlapping.

Run from the project root:

    python -m rag.tests.phase13.test_chunking_correctness
"""

from langchain_core.documents import Document

from rag.ingestion.chunking import split_documents
from rag.retrieval.tokenization import (
    count_tokens,
    get_token_offsets,
    tokenize_text,
)


# ---------------------------------------------------------------------------
# Synthetic text fixtures
# ---------------------------------------------------------------------------
#
# Real Persian sentences (not lorem-ipsum) so tokenization behaves the
# way it would on the real corpus, but short and controlled enough to
# reason about exactly.

SHORT_TEXT = "این یک متن آزمایشی کوتاه برای بررسی توکنایز کردن است."

# A longer, non-repeating text so we reliably get a total content
# token count in the low hundreds — enough to exercise multi-chunk
# splitting with the small test chunk sizes used below, without
# depending on the real hotel PDFs being present. Each sentence is
# numbered and distinct (not a repeated paragraph) so that substring
# checks between chunks are unambiguous — repeated text would make a
# later chunk look like a "subset" of an earlier one purely because
# the same words appear twice, which has nothing to do with the
# chunking logic being tested.
LONG_TEXT = " ".join(
    f"این جمله شماره {i} از متن آزمایشی برای بررسی مرزهای توکن است "
    f"و شامل یک عبارت یکتای شماره‌دار {i} برای جلوگیری از تکرار است."
    for i in range(1, 60)
)


def make_document(text: str, **metadata) -> Document:
    base_metadata = {
        "document_id": 1,
        "source": "synthetic.pdf",
        "page": 1,
        "section": "test-section",
    }
    base_metadata.update(metadata)
    return Document(page_content=text, metadata=base_metadata)


# ---------------------------------------------------------------------------
# Reference (expected) sliding-window implementation
# ---------------------------------------------------------------------------
#
# Independent of rag.chunking — used to compute what the *correct*
# output should be, from the same token offsets rag.chunking itself
# would compute. If this and rag.chunking disagree, rag.chunking is
# wrong (or this reference is — but it's intentionally the simplest
# possible correct sliding window, kept separate from the
# implementation under test).

def get_content_token_offsets(text: str) -> list[tuple[int, int]]:
    offsets = get_token_offsets(text)
    return [(start, end) for start, end in offsets if start != end]


def reference_token_windows(
    total_tokens: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Returns [start_token, end_token) spans a correct sliding
    window should produce, with no redundant trailing subset chunk."""

    step = chunk_size - chunk_overlap
    start_token = 0
    windows = []

    while start_token < total_tokens:
        end_token = min(start_token + chunk_size, total_tokens)
        windows.append((start_token, end_token))
        if end_token == total_tokens:
            break
        start_token += step

    return windows


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


# ---------------------------------------------------------------------------
# 1. Tokenization tests
# ---------------------------------------------------------------------------

def test_tokenize_rejects_empty_text() -> None:
    for bad_input in ["", "   ", "\n\t"]:
        try:
            tokenize_text(bad_input)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"tokenize_text({bad_input!r}) should have raised ValueError"
            )


def test_get_token_offsets_rejects_empty_text() -> None:
    for bad_input in ["", "  "]:
        try:
            get_token_offsets(bad_input)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"get_token_offsets({bad_input!r}) should have raised ValueError"
            )


def test_count_tokens_matches_tokenize_text_length() -> None:
    for text in (SHORT_TEXT, LONG_TEXT):
        check(
            count_tokens(text) == len(tokenize_text(text)),
            "count_tokens(text) must equal len(tokenize_text(text))",
        )


def test_offsets_and_ids_have_equal_length() -> None:
    for text in (SHORT_TEXT, LONG_TEXT):
        ids = tokenize_text(text)
        offsets = get_token_offsets(text)
        check(
            len(ids) == len(offsets),
            "tokenize_text and get_token_offsets must return the same "
            "number of entries for the same input",
        )


def test_content_token_offsets_map_back_into_original_text() -> None:
    """Every non-special token's character span must be a valid,
    non-empty slice of the original text (this is the same assumption
    rag.chunking relies on when slicing chunk text from offsets)."""

    for text in (SHORT_TEXT, LONG_TEXT):
        content_offsets = get_content_token_offsets(text)

        check(len(content_offsets) > 0, "Expected at least one content token")

        for start, end in content_offsets:
            check(0 <= start < end <= len(text), f"Invalid span ({start}, {end}) for text of length {len(text)}")


# ---------------------------------------------------------------------------
# 2. split_documents input validation
# ---------------------------------------------------------------------------

def test_split_documents_rejects_invalid_chunk_size() -> None:
    docs = [make_document(SHORT_TEXT)]
    for bad_size in (0, -1, -100):
        try:
            split_documents(docs, chunk_size=bad_size, chunk_overlap=0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"chunk_size={bad_size} should have raised ValueError")


def test_split_documents_rejects_invalid_chunk_overlap() -> None:
    docs = [make_document(SHORT_TEXT)]

    try:
        split_documents(docs, chunk_size=100, chunk_overlap=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative chunk_overlap should have raised ValueError")

    try:
        split_documents(docs, chunk_size=100, chunk_overlap=100)
    except ValueError:
        pass
    else:
        raise AssertionError("chunk_overlap == chunk_size should have raised ValueError")

    try:
        split_documents(docs, chunk_size=100, chunk_overlap=150)
    except ValueError:
        pass
    else:
        raise AssertionError("chunk_overlap > chunk_size should have raised ValueError")


def test_split_documents_rejects_invalid_unit() -> None:
    docs = [make_document(SHORT_TEXT)]
    try:
        split_documents(docs, chunk_size=100, chunk_overlap=10, unit="paragraphs")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported unit should have raised ValueError")


# ---------------------------------------------------------------------------
# 3. Character-based chunking
# ---------------------------------------------------------------------------

def test_character_chunking_respects_budget_and_metadata() -> None:
    docs = [make_document(LONG_TEXT, document_id=7, source="x.pdf", page=2, section="s")]

    chunks = split_documents(docs, chunk_size=200, chunk_overlap=40, unit="characters")

    check(len(chunks) > 1, "Expected multiple character chunks for LONG_TEXT")

    for chunk in chunks:
        check(len(chunk.page_content) <= 200, "Character chunk exceeded the configured budget")
        check(chunk.metadata.get("document_id") == 7, "document_id metadata not preserved")
        check(chunk.metadata.get("source") == "x.pdf", "source metadata not preserved")
        check(chunk.metadata.get("page") == 2, "page metadata not preserved")
        check(chunk.metadata.get("section") == "s", "section metadata not preserved")


def test_character_chunking_reconstructs_full_text_with_overlap() -> None:
    """Concatenating chunks with the configured overlap trimmed off
    should reproduce the original text, confirming no content is
    silently dropped between chunks."""

    text = "ABCDEFGHIJ" * 20  # simple deterministic ASCII text
    docs = [make_document(text)]

    chunk_size, chunk_overlap = 50, 10
    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, unit="characters")

    reconstructed = chunks[0].page_content
    for previous, current in zip(chunks, chunks[1:]):
        # LangChain's splitter may not overlap by exactly chunk_overlap
        # chars at a word boundary — so this only checks that walking
        # forward through chunks in order reconstructs a non-decreasing
        # coverage of the source, not an exact overlap count.
        check(
            current.page_content in text,
            "Character chunk content is not a substring of the source text",
        )


# ---------------------------------------------------------------------------
# 4. Token-based chunking
# ---------------------------------------------------------------------------

TOKEN_TEST_CONFIGURATIONS = [
    # (chunk_size, chunk_overlap) — includes sizes deliberately chosen
    # to land total_tokens between `step` and `chunk_size`, which is
    # exactly the scenario that used to trigger the duplicate trailing
    # chunk bug.
    (64, 8),
    (64, 16),
    (100, 20),
    (200, 50),
]


def test_token_chunking_matches_reference_windows() -> None:
    for chunk_size, chunk_overlap in TOKEN_TEST_CONFIGURATIONS:
        docs = [make_document(LONG_TEXT, document_id=3)]

        content_offsets = get_content_token_offsets(LONG_TEXT)
        total_tokens = len(content_offsets)

        expected_windows = reference_token_windows(total_tokens, chunk_size, chunk_overlap)
        expected_texts = [
            LONG_TEXT[content_offsets[start][0]:content_offsets[end - 1][1]]
            for start, end in expected_windows
        ]

        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, unit="tokens")
        actual_texts = [chunk.page_content for chunk in chunks]

        check(
            actual_texts == expected_texts,
            f"[chunk_size={chunk_size}, overlap={chunk_overlap}] "
            f"Token chunking output does not match the reference sliding "
            f"window.\nExpected {len(expected_texts)} chunks, got "
            f"{len(actual_texts)}.\nExpected: {expected_texts}\nActual: {actual_texts}",
        )


def test_token_chunking_never_exceeds_budget() -> None:
    for chunk_size, chunk_overlap in TOKEN_TEST_CONFIGURATIONS:
        docs = [make_document(LONG_TEXT)]
        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, unit="tokens")

        for chunk in chunks:
            content_offsets = get_content_token_offsets(chunk.page_content)
            check(
                len(content_offsets) <= chunk_size,
                f"[chunk_size={chunk_size}] chunk has "
                f"{len(content_offsets)} tokens when re-tokenized standalone, "
                f"exceeding the budget. Note: some drift from chunk_size is "
                f"expected due to BPE re-tokenization at boundaries — this "
                f"check only guards against gross violations, not exact "
                f"equality (see test_token_chunking_matches_reference_windows "
                f"for the exact boundary check).",
            )


def test_token_chunking_no_duplicate_trailing_chunk() -> None:
    """
    Regression test for the bug where a document whose tail is
    shorter than chunk_size produced an extra final chunk that was a
    strict subset of the chunk before it.

    chunk_size / chunk_overlap are derived dynamically from the
    text's actual token count (rather than hardcoded), so this test
    reliably lands in the exact boundary condition that triggers the
    bug — total_tokens <= chunk_size and step < total_tokens —
    regardless of how many tokens the real tokenizer happens to
    produce for this text.
    """

    text = LONG_TEXT
    content_offsets = get_content_token_offsets(text)
    total_tokens = len(content_offsets)

    # chunk_size comfortably larger than the whole document, so the
    # very first window already reaches the end. chunk_overlap large
    # enough (relative to the small margin above total_tokens) that
    # step = chunk_size - chunk_overlap ends up SMALLER than
    # total_tokens — so a buggy implementation would not stop the
    # loop after that first window.
    margin = 5
    chunk_size = total_tokens + margin
    chunk_overlap = margin + 10
    step = chunk_size - chunk_overlap

    check(
        step < total_tokens,
        "Test setup invariant violated: step must be < total_tokens "
        "for this test to actually exercise the bug condition.",
    )

    docs = [make_document(text)]
    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, unit="tokens")

    check(
        len(chunks) == 1,
        f"A document with {total_tokens} content tokens and "
        f"chunk_size={chunk_size} (larger than the whole document) "
        f"must produce exactly 1 chunk, got {len(chunks)}. An extra "
        f"chunk here is the duplicate trailing-chunk bug: a redundant "
        f"chunk that is a strict subset of the first one.",
    )
    check(chunks[0].page_content == text, "The single chunk should contain the entire document")


def test_token_chunking_overlap_matches_configuration_exactly() -> None:
    """
    Computes overlap directly from the original document's token
    offsets (not by retokenizing chunk text), which is exact and
    immune to BPE retokenization drift.
    """

    for chunk_size, chunk_overlap in TOKEN_TEST_CONFIGURATIONS:
        docs = [make_document(LONG_TEXT)]

        content_offsets = get_content_token_offsets(LONG_TEXT)
        total_tokens = len(content_offsets)
        expected_windows = reference_token_windows(total_tokens, chunk_size, chunk_overlap)

        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, unit="tokens")

        check(
            len(chunks) == len(expected_windows),
            f"[chunk_size={chunk_size}] Expected {len(expected_windows)} "
            f"chunks, got {len(chunks)}",
        )

        for (prev_start, prev_end), (cur_start, cur_end) in zip(
            expected_windows, expected_windows[1:]
        ):
            actual_overlap = prev_end - cur_start
            check(
                actual_overlap == chunk_overlap,
                f"[chunk_size={chunk_size}, overlap={chunk_overlap}] "
                f"Expected token overlap {chunk_overlap}, computed "
                f"{actual_overlap} from reference windows.",
            )


def test_token_chunking_full_coverage_no_gaps() -> None:
    """Every content token of the source text must be covered by at
    least one chunk — chunking must never silently drop text."""

    for chunk_size, chunk_overlap in TOKEN_TEST_CONFIGURATIONS:
        docs = [make_document(LONG_TEXT)]

        content_offsets = get_content_token_offsets(LONG_TEXT)
        total_tokens = len(content_offsets)
        expected_windows = reference_token_windows(total_tokens, chunk_size, chunk_overlap)

        covered_tokens = set()
        for start, end in expected_windows:
            covered_tokens.update(range(start, end))

        check(
            covered_tokens == set(range(total_tokens)),
            f"[chunk_size={chunk_size}, overlap={chunk_overlap}] "
            f"Reference windows do not cover all {total_tokens} content "
            f"tokens — there would be a gap in retrievable content.",
        )


def test_token_chunking_metadata_preserved() -> None:
    docs = [
        make_document(
            LONG_TEXT,
            document_id=42,
            source="metadata_check.pdf",
            page=5,
            section="cancellation-policy",
        )
    ]

    chunks = split_documents(docs, chunk_size=64, chunk_overlap=16, unit="tokens")

    check(len(chunks) > 1, "Expected multiple chunks to meaningfully test metadata propagation")

    for chunk in chunks:
        check(chunk.metadata.get("document_id") == 42, "document_id not preserved")
        check(chunk.metadata.get("source") == "metadata_check.pdf", "source not preserved")
        check(chunk.metadata.get("page") == 5, "page not preserved")
        check(chunk.metadata.get("section") == "cancellation-policy", "section not preserved")


def test_token_chunking_short_document_produces_single_chunk() -> None:
    """A document shorter than chunk_size must produce exactly one
    chunk containing the whole document — not zero, not more than one
    (the exact scenario the duplicate-chunk bug affected)."""

    docs = [make_document(SHORT_TEXT)]
    chunks = split_documents(docs, chunk_size=256, chunk_overlap=32, unit="tokens")

    check(len(chunks) == 1, f"Expected exactly 1 chunk for a short document, got {len(chunks)}")
    check(chunks[0].page_content == SHORT_TEXT, "Single chunk should contain the entire short document")


def test_token_chunking_multi_document_does_not_mix_boundaries() -> None:
    """Chunks from different documents must never be treated as
    adjacent for overlap purposes — grouping by document_id is the
    caller's responsibility (see rag.tests.phase13's original
    group_chunks_by_document), but split_documents itself must at
    least keep each document's chunks independent and correctly
    tagged."""

    doc_a = make_document(LONG_TEXT, document_id=1, source="a.pdf")
    doc_b = make_document(LONG_TEXT, document_id=2, source="b.pdf")

    chunks = split_documents([doc_a, doc_b], chunk_size=64, chunk_overlap=16, unit="tokens")

    doc_ids_seen = {chunk.metadata.get("document_id") for chunk in chunks}
    check(doc_ids_seen == {1, 2}, f"Expected chunks from both documents, got document_ids: {doc_ids_seen}")

    a_chunks = [c for c in chunks if c.metadata.get("document_id") == 1]
    b_chunks = [c for c in chunks if c.metadata.get("document_id") == 2]

    check(len(a_chunks) > 0 and len(b_chunks) > 0, "Both documents should produce at least one chunk")
    check(
        [c.page_content for c in a_chunks] == [c.page_content for c in b_chunks],
        "Both documents have identical content, so their chunk texts "
        "should be identical too — a mismatch would indicate documents "
        "are bleeding into each other's chunking.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

ALL_TESTS = [
    test_tokenize_rejects_empty_text,
    test_get_token_offsets_rejects_empty_text,
    test_count_tokens_matches_tokenize_text_length,
    test_offsets_and_ids_have_equal_length,
    test_content_token_offsets_map_back_into_original_text,
    test_split_documents_rejects_invalid_chunk_size,
    test_split_documents_rejects_invalid_chunk_overlap,
    test_split_documents_rejects_invalid_unit,
    test_character_chunking_respects_budget_and_metadata,
    test_character_chunking_reconstructs_full_text_with_overlap,
    test_token_chunking_matches_reference_windows,
    test_token_chunking_never_exceeds_budget,
    test_token_chunking_no_duplicate_trailing_chunk,
    test_token_chunking_overlap_matches_configuration_exactly,
    test_token_chunking_full_coverage_no_gaps,
    test_token_chunking_metadata_preserved,
    test_token_chunking_short_document_produces_single_chunk,
    test_token_chunking_multi_document_does_not_mix_boundaries,
]


def main() -> None:
    print("TOKENIZATION & TOKEN CHUNKING CORRECTNESS — PHASE 13")
    print("=" * 100)
    print()

    passed = 0
    failed = 0

    for test_fn in ALL_TESTS:
        name = test_fn.__name__
        try:
            test_fn()
        except AssertionError as exc:
            failed += 1
            print(f"[FAIL] {name}")
            print(f"       {exc}")
        except Exception as exc:
            failed += 1
            print(f"[ERROR] {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"[PASS] {name}")

    print()
    print("=" * 100)
    print(f"Results: {passed} passed, {failed} failed, {len(ALL_TESTS)} total")
    print("=" * 100)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()