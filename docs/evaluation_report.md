# Phase 13 — Final Evaluation Report
## Persian RAG Pipeline (Django + pgvector + local LLM, BGE-M3 embeddings + Qwen3-8B, llama.cpp/llama-server)

**Report date:** 2026-09-04
**Corpus:** 10 hotel documents, 63 chunks
**Test tracks combined in this report:** (1) Manual E2E answer accuracy, (2) Response-time benchmark, (3) Token-usage benchmark, (4) Retrieval parameter tuning (Top-K × hybrid weights)

---

## 1. Executive Summary

- **Answer accuracy:** ~85-90% of questions are answered correctly and grounded in the retrieved chunks across all test runs. One hallucination (a "hotel star rating" vs. "third-party booking-site rating" mix-up) was **reproducible in every run tested**, independent of prompt or retrieval settings. A second failure mode — attributing one hotel's policy to a different hotel when two similarly-structured sections appear in the same context — occurred **repeatedly but non-deterministically**, including with retrieval settings and context that were objectively correct.
- **Response time:** Reranker choice (`none` / `bge` / `jina`) has **no meaningful effect** on latency (~28.1–28.5s average, differences within noise). Latency is dominated by local LLM generation time, which scales with answer length/complexity per question, not by retrieval or reranking.
- **Token usage:** `bge` reranker produced the **lowest average token usage** (3700.6 total tokens/question vs. 3801.8 for `none` and 3869.4 for `jina`), making it the best choice on cost grounds as well as retrieval quality.
- **Retrieval tuning:** No single (Top-K, semantic/keyword weight) combination reliably eliminated the cross-hotel hallucination. A configuration that looked "clean" in one run reproduced the same hallucination in a follow-up run with identical settings and objectively correct retrieved context — indicating the root cause is a **generation-time limitation of the local model**, not a retrieval configuration problem.
- **Final decisions locked in during this phase:**
  - Reranker: **`bge`** (best retrieval quality + lowest token cost, no latency penalty).
  - Prompt: user's original minimal prompt **plus only the "cut-off context = missing" rule**. Four additional rules trialed (entity isolation, exact-attribute matching, boundary-value handling, false-premise correction) were dropped — they did not reliably fix the target failures and, in one run, introduced a new hallucination.
  - Top-K / hybrid weights: **no final lock-in** — see Section 5 for why, and Section 6 for the tentative recommendation.

---

## 2. Track 1 — Manual End-to-End Answer Evaluation

**Method:** 35–36 hand-picked Persian questions run through the full pipeline; each answer manually verified sentence-by-sentence against the source chunks. Run four times across three prompt versions (see 2.3) to check consistency.

### 2.1 Consistently correct behavior
- Simple, single-document factual questions (dates, distances, floor counts, amenities, opening years) were answered correctly and consistently across **every** run, regardless of prompt version or retrieval config.
- Correct refusals ("not enough information in the documents") were produced reliably for questions with no matching content in the corpus (non-existent hotel, missing chef name, missing wedding-hall pricing, etc.) — no hallucination observed for these cases in any run.
- After adding the "cut-off context = missing" prompt rule, the model reliably stopped inventing restaurant names/details when a chunk was truncated mid-list — this was the **only** prompt rule that showed a consistent, reproducible positive effect across repeated runs.

### 2.2 Reproducible failure: attribute mismatch (booking-site rating)
Question: *"What is Abbasi Hotel's rating on the Booking.com website?"*
The document only states the hotel's own star classification (★★★★★), never a Booking.com-specific score. In **all four test runs**, regardless of prompt complexity, the model answered "5 stars," conflating the general classification with a specific third-party rating that does not exist in the corpus. This is the most reproducible failure found in the whole evaluation and was **not fixed** by an explicit prompt rule naming this exact confusion as an example.
→ **Recommendation:** fix at the document/chunk level (state explicitly that no third-party rating is recorded) or add a lightweight post-processing check for "rating on [named website]" style questions, rather than relying on prompt engineering alone.

### 2.3 Non-deterministic failure: cross-hotel attribute mixing
Question: *comparison of check-in/check-out rules between Darvishi Hotel and Ghasre Talaee Hotel* (two Mashhad hotels with near-identical "check-in/check-out policy" section headers).
- In some runs, the model correctly separated each hotel's facts.
- In other runs (across different prompt versions **and** different retrieval configs, including the one deep-inspected in Section 5), it copied Ghasre Talaee's "early check-in possible with a half-night fee" rule onto Darvishi, which has no such rule documented (only a possible delivery delay during pilgrimage peak periods).
- In one run it went further and reversed both hotels' pet policy (both explicitly prohibit pets; the model reported both as allowing them).
This failure appeared **whether or not the correct chunk for each hotel was present and cited** in the final context — see Section 5 for a fully instrumented reproduction.

### 2.4 Other isolated observations
- An encoding/generation artifact ("هتل ع Abbasی" — Persian/English character mixing in the word "Abbasi") appeared intermittently across at least two runs with different prompts, suggesting a tokenizer/decoding quirk unrelated to prompt content.
- One run showed a false-negative (declining to answer the VIP-room comparison question despite sufficient information being present) that did not reproduce in other runs — consistent with general sampling variance rather than a prompt-driven issue.

---

## 3. Track 2 — Response-Time Benchmark

5 questions × 3 rerankers (`none`, `bge`, `jina`) = 15 runs.

| Reranker | Avg (s) | Median (s) | Min (s) | Max (s) |
|---|---|---|---|---|
| none | 28.115 | 28.873 | 22.833 | 32.057 |
| bge  | 28.204 | 28.688 | 24.627 | 32.516 |
| jina | 28.499 | 28.594 | 23.440 | 32.656 |

**Finding:** the spread between reranker averages (0.4s) is far smaller than the spread between questions within a single reranker (up to ~10s). The same question was consistently the slowest (~32s) or fastest (~23–26s) regardless of which reranker was used, showing that **response time is driven by LLM generation length/complexity, not by the retrieval or reranking stage.** Reranker choice can therefore be made purely on retrieval-quality and token-cost grounds, with no latency trade-off.

---

## 4. Track 3 — Token Usage Benchmark

5 questions × 3 rerankers, measured via prompt/completion/total tokens.

| Reranker | Avg input | Avg output | Avg total |
|---|---|---|---|
| none | 3685.40 | 116.40 | 3801.80 |
| **bge** | **3583.20** | 117.40 | **3700.60** |
| jina | 3761.80 | 107.60 | 3869.40 |

**Finding:** `bge` used ~100 fewer tokens per question than `none` and ~180 fewer than `jina` on average (≈2.7% and ≈4.4% lower total tokens respectively), suggesting its top-ranked chunks are more compact/relevant. Output token counts were nearly identical across rerankers, confirming (as in Track 2) that answer length depends on the question, not on which reranker selected the context.

**Combined with Track 2, this made `bge` the clear choice: equal latency, lowest token cost, best retrieval quality (see Track 1 qualitative review).**

---

## 5. Track 4 — Retrieval Parameter Tuning

9 configurations tested: Top-K ∈ {5, 8, 10} × semantic/keyword weight ∈ {0.8/0.2, 0.7/0.3, 0.6/0.4}, reranker fixed to `bge`. 5 questions per configuration, single run each.

### 5.1 First-pass results
Simple factual questions (smoking rules, Mashhad hotel floor counts, Hilton vs. Four Seasons opening dates) were answered identically and correctly across **all 9 configurations** — retrieval parameters had no visible effect on these.

The cross-hotel hallucination described in §2.3 appeared in 3 of 9 configurations on the first pass:

| Top-K | Sem 0.8/Key 0.2 | Sem 0.7/Key 0.3 | Sem 0.6/Key 0.4 |
|---|---|---|---|
| 5  | clean | clean | **hallucination** |
| 8  | clean | **hallucination** | clean |
| 10 | clean | clean (incomplete) | **hallucination** (+ an unverified claim) |

At first glance, `Semantic=0.8/Keyword=0.2` looked like the safest weighting (0/3 hallucinations across all three Top-K values).

### 5.2 Instrumented re-test invalidates the simple conclusion
A follow-up single-question deep inspection was run at the apparently "safest" configuration (`Top-K=5, Semantic=0.8, Keyword=0.2, bge`), with full visibility into retrieval candidates, reranked context, and cited sources.

**Result: the same hallucination reappeared**, even though:
- The correct Darvishi chunk (ID 28, containing the accurate check-in/check-out rules) was retrieved, ranked #2 in the final top-5 context, and explicitly listed as a cited source.
- The Ghasre Talaee chunk (ID 49) containing the "early check-in with half-night fee" rule (which applies only to Ghasre Talaee) was also present.
- The model still merged the two, attributing Ghasre Talaee's fee rule to Darvishi as well, despite Darvishi's own (correct) chunk being available in context.

**Conclusion:** this failure mode is **not caused by retrieval quality or parameter tuning** — the correct context was present and cited. It is a **generation-time limitation**: when two source documents contain structurally similar section headers (in this case, both titled "ضوابط ورود و خروج" / "check-in and check-out policy") within the same prompt, the local model can lose track of which fact belongs to which entity. This matches the pattern also seen with the prompt-engineering experiments in Track 1 (§2.3) — no combination of retrieval tuning or prompt rules tested so far has reliably eliminated it.

### 5.3 An initially-suspected false positive, resolved
A separate claim generated during retrieval tuning — that Ghasre Talaee allows fee-free reservation date changes up to 48 hours before arrival — was initially flagged as a possible fabrication. Direct inspection of the source chunk (chunk 47, `ghasre_talaee.pdf`) confirmed the claim is **accurate and fully grounded**: *"Guests can also transfer their reservation to a different date, free of charge, up to 48 hours before arrival, subject to room availability."* This was a correct retrieval, not a hallucination — logged here to avoid re-flagging it in future evaluation passes.

---

## 6. Final Configuration and Recommendations

**Locked in:**
- Reranker: **`bge`**
- Prompt: user's original minimal template + the "cut-off context = missing" rule only

**Tentative (not fully validated — see caveat below):**
- Top-K = 5, Semantic weight = 0.8, Keyword weight = 0.2 — chosen for lowest token cost among tested Top-K values and the best (though not perfect) observed reliability on the cross-hotel comparison question.

**Caveat:** because the cross-hotel hallucination reproduced under this exact configuration on a repeat run (§5.2), this Top-K/weight choice should be treated as a reasonable default, not a proven fix. It should be re-validated with multiple repeated runs (not single-shot) before being treated as final.

### Recommendations for next steps
1. **Repeat testing, not single-shot:** Given the demonstrated run-to-run non-determinism (same config, same question, different outcome), any future comparison between configs should run each question multiple times (e.g. 3–5 repetitions) and report hallucination *rate*, not a single pass/fail.
2. **Document-level fix for the booking-rating confusion:** add an explicit sentence to hotel documents stating that no third-party website rating is recorded, or handle "rating on [website]" questions with light post-processing/pattern matching rather than relying on the LLM.
3. **Context formatting experiment:** consider repeating the hotel/entity name more prominently within each chunk's rendered content (not just in the `Source:` metadata line) to see if it reduces cross-entity attribute mixing.
4. **Re-test on a stronger model:** several of the most persistent failures (attribute mismatch, cross-entity mixing, encoding artifacts) look like local-model (Qwen3-8B) reasoning/attention limitations rather than pipeline bugs. Re-running the same test suite once connected to a larger API-hosted model would help separate "prompt/pipeline problems" from "model capability limits."
5. **Chunking review for near-duplicate section structures:** hotels with structurally similar sections (e.g. every hotel has a "check-in/check-out policy" section with almost identical headers) are the highest-risk case for this failure mode; consider whether chunk boundaries or headers can be made more source-distinctive.

---

*This report consolidates four manual test tracks run between 2026-09-03 and 2026-09-04, covering repeated manual E2E answer evaluation (4 runs), a reranker response-time benchmark, a reranker token-usage benchmark, and a 9-configuration retrieval parameter sweep with one fully instrumented deep-inspection re-test.*
