# rag/score_fusion.py

def normalize_scores(scores: list[float]) -> list[float]:
    """
    Normalize scores to the [0, 1] range using Min-Max normalization.

    Args:
        scores:
            A list of relevance scores where higher is better.

    Returns:
        Normalized scores in the [0, 1] range.

    Notes:
        If all scores are identical, every normalized score is 1.0.
    """

    if not scores:
        return []

    minimum = min(scores)
    maximum = max(scores)

    if maximum == minimum:
        return [1.0 for _ in scores]

    return [
        (score - minimum) / (maximum - minimum)
        for score in scores
    ]


def fuse_retrieval_results(
    semantic_results: list[dict],
    keyword_results: list[dict],
    semantic_weight: float = 0.8,
    keyword_weight: float = 0.2,
) -> list[dict]:
    """
    Combine semantic and keyword retrieval results into one ranked list.

    Semantic retrieval provides cosine distance, where lower is better.
    Keyword retrieval provides a relevance score, where higher is better.

    Both signals are converted into normalized relevance scores before
    weighted fusion.

    Args:
        semantic_results:
            Results returned by semantic retrieval. Each result must
            contain an ``id`` and ``distance``.

        keyword_results:
            Results returned by keyword retrieval. Each result must
            contain an ``id`` and ``score``.

        semantic_weight:
            Weight assigned to the semantic relevance signal.

        keyword_weight:
            Weight assigned to the keyword relevance signal.

    Returns:
        A deduplicated list of chunks ordered by descending
        ``hybrid_score``.

    Raises:
        ValueError:
            If weights are invalid or their sum is zero.
    """

    if semantic_weight < 0:
        raise ValueError(
            "semantic_weight cannot be negative"
        )

    if keyword_weight < 0:
        raise ValueError(
            "keyword_weight cannot be negative"
        )

    if semantic_weight == 0 and keyword_weight == 0:
        raise ValueError(
            "At least one retrieval weight must be greater than 0"
        )

    # ---------------------------------------------------------------
    # Semantic scores
    # ---------------------------------------------------------------

    semantic_scores = [
        1.0 - result["distance"]
        for result in semantic_results
    ]

    normalized_semantic_scores = normalize_scores(
        semantic_scores
    )

    semantic_by_id = {
        result["id"]: (
            result,
            normalized_score,
        )
        for result, normalized_score
        in zip(
            semantic_results,
            normalized_semantic_scores,
        )
    }

    # ---------------------------------------------------------------
    # Keyword scores
    # ---------------------------------------------------------------

    keyword_scores = [
        result["score"]
        for result in keyword_results
        if result["score"] is not None
    ]

    normalized_keyword_scores = normalize_scores(
        keyword_scores
    )

    keyword_by_id = {}

    normalized_index = 0

    for result in keyword_results:
        score = result["score"]

        if score is None:
            normalized_score = 0.0
        else:
            normalized_score = (
                normalized_keyword_scores[normalized_index]
            )
            normalized_index += 1

        keyword_by_id[result["id"]] = (
            result,
            normalized_score,
        )

    # ---------------------------------------------------------------
    # Candidate pool
    # ---------------------------------------------------------------

    candidate_ids = (
        set(semantic_by_id)
        | set(keyword_by_id)
    )

    fused_results = []

    for chunk_id in candidate_ids:
        semantic_entry = semantic_by_id.get(chunk_id)
        keyword_entry = keyword_by_id.get(chunk_id)

        if semantic_entry is not None:
            base_result = semantic_entry[0]
            semantic_score = semantic_entry[1]
        else:
            base_result = keyword_entry[0]
            semantic_score = 0.0

        if keyword_entry is not None:
            keyword_score = keyword_entry[1]
        else:
            keyword_score = 0.0

        hybrid_score = (
            semantic_weight * semantic_score
            + keyword_weight * keyword_score
        )

        result = base_result.copy()

        result["semantic_score"] = semantic_score
        result["keyword_score"] = keyword_score
        result["hybrid_score"] = hybrid_score

        fused_results.append(result)

    # ---------------------------------------------------------------
    # Final ordering
    # ---------------------------------------------------------------

    fused_results.sort(
        key=lambda result: (
            result["hybrid_score"],
            result["id"],
        ),
        reverse=True,
    )

    return fused_results