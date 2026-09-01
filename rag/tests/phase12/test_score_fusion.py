"""
Unit tests for score normalization and retrieval score fusion.

These tests verify:

    - Min-Max score normalization.
    - Semantic distance conversion.
    - Semantic and keyword score fusion.
    - Duplicate chunk merging.
    - Semantic-only results.
    - Keyword-only results.
    - Empty inputs.
    - Result ordering.
    - Weight validation.

Run with:

    python -m unittest rag.tests.phase12.test_score_fusion -v
"""

import unittest

from rag.retrieval.score_fusion import (
    fuse_retrieval_results,
    normalize_scores,
)


class ScoreFusionTests(unittest.TestCase):
    """Unit tests for score normalization and retrieval fusion."""

    def test_normalize_scores(self):
        """Scores should be normalized to the [0, 1] range."""

        scores = [
            10.0,
            20.0,
            30.0,
        ]

        normalized = normalize_scores(scores)

        self.assertEqual(
            normalized,
            [
                0.0,
                0.5,
                1.0,
            ],
        )

    def test_normalize_scores_empty_list(self):
        """An empty score list should return an empty list."""

        self.assertEqual(
            normalize_scores([]),
            [],
        )

    def test_normalize_scores_identical_values(self):
        """
        Identical scores should all normalize to 1.0.
        """

        scores = [
            5.0,
            5.0,
            5.0,
        ]

        normalized = normalize_scores(scores)

        self.assertEqual(
            normalized,
            [
                1.0,
                1.0,
                1.0,
            ],
        )

    def test_semantic_distance_is_converted_to_relevance(self):
        """
        Lower semantic distance should produce a higher semantic score.
        """

        semantic_results = [
            {
                "id": 1,
                "distance": 0.10,
                "content": "best semantic result",
            },
            {
                "id": 2,
                "distance": 0.40,
                "content": "weaker semantic result",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=semantic_results,
            keyword_results=[],
        )

        result_by_id = {
            result["id"]: result
            for result in results
        }

        self.assertGreater(
            result_by_id[1]["semantic_score"],
            result_by_id[2]["semantic_score"],
        )

        self.assertEqual(
            result_by_id[1]["semantic_score"],
            1.0,
        )

        self.assertEqual(
            result_by_id[2]["semantic_score"],
            0.0,
        )

    def test_keyword_scores_are_normalized(self):
        """
        Higher keyword scores should produce higher normalized
        keyword scores.
        """

        keyword_results = [
            {
                "id": 1,
                "score": 10.0,
                "content": "best keyword result",
            },
            {
                "id": 2,
                "score": 5.0,
                "content": "weaker keyword result",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=[],
            keyword_results=keyword_results,
        )

        result_by_id = {
            result["id"]: result
            for result in results
        }

        self.assertEqual(
            result_by_id[1]["keyword_score"],
            1.0,
        )

        self.assertEqual(
            result_by_id[2]["keyword_score"],
            0.0,
        )

    def test_duplicate_chunks_are_merged(self):
        """
        A chunk retrieved by both semantic and keyword search
        must appear only once.
        """

        semantic_results = [
            {
                "id": 1,
                "distance": 0.10,
                "content": "shared chunk",
            },
        ]

        keyword_results = [
            {
                "id": 1,
                "score": 10.0,
                "content": "shared chunk",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
        )

        self.assertEqual(
            len(results),
            1,
        )

        self.assertEqual(
            results[0]["id"],
            1,
        )

        self.assertGreater(
            results[0]["semantic_score"],
            0,
        )

        self.assertGreater(
            results[0]["keyword_score"],
            0,
        )

        self.assertGreater(
            results[0]["hybrid_score"],
            0,
        )

    def test_semantic_only_results_are_supported(self):
        """
        Fusion should preserve semantic results when keyword
        retrieval returns nothing.
        """

        semantic_results = [
            {
                "id": 1,
                "distance": 0.10,
                "content": "semantic result 1",
            },
            {
                "id": 2,
                "distance": 0.30,
                "content": "semantic result 2",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=semantic_results,
            keyword_results=[],
        )

        self.assertEqual(
            len(results),
            2,
        )

        self.assertEqual(
            {
                result["id"]
                for result in results
            },
            {1, 2},
        )

        for result in results:
            self.assertEqual(
                result["keyword_score"],
                0.0,
            )

    def test_keyword_only_results_are_supported(self):
        """
        Fusion should preserve keyword results when semantic
        retrieval returns nothing.
        """

        keyword_results = [
            {
                "id": 1,
                "score": 10.0,
                "content": "keyword result 1",
            },
            {
                "id": 2,
                "score": 5.0,
                "content": "keyword result 2",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=[],
            keyword_results=keyword_results,
        )

        self.assertEqual(
            len(results),
            2,
        )

        self.assertEqual(
            {
                result["id"]
                for result in results
            },
            {1, 2},
        )

        for result in results:
            self.assertEqual(
                result["semantic_score"],
                0.0,
            )

    def test_empty_inputs_return_empty_list(self):
        """
        Empty semantic and keyword results should produce
        an empty fused result.
        """

        results = fuse_retrieval_results(
            semantic_results=[],
            keyword_results=[],
        )

        self.assertEqual(
            results,
            [],
        )

    def test_results_are_ordered_by_hybrid_score(self):
        """
        Results must be ordered by descending hybrid score.
        """

        semantic_results = [
            {
                "id": 1,
                "distance": 0.10,
                "content": "semantic result 1",
            },
            {
                "id": 2,
                "distance": 0.40,
                "content": "semantic result 2",
            },
        ]

        keyword_results = [
            {
                "id": 2,
                "score": 10.0,
                "content": "keyword result 2",
            },
            {
                "id": 3,
                "score": 5.0,
                "content": "keyword result 3",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
        )

        hybrid_scores = [
            result["hybrid_score"]
            for result in results
        ]

        self.assertEqual(
            hybrid_scores,
            sorted(
                hybrid_scores,
                reverse=True,
            ),
        )

    def test_weights_are_applied(self):
        """
        Semantic and keyword weights must affect the final
        hybrid score.
        """

        semantic_results = [
            {
                "id": 1,
                "distance": 0.10,
                "content": "semantic result",
            },
            {
                "id": 2,
                "distance": 0.30,
                "content": "semantic result",
            },
        ]

        keyword_results = [
            {
                "id": 1,
                "score": 1.0,
                "content": "keyword result",
            },
            {
                "id": 2,
                "score": 10.0,
                "content": "keyword result",
            },
        ]

        semantic_heavy = fuse_retrieval_results(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            semantic_weight=0.9,
            keyword_weight=0.1,
        )

        keyword_heavy = fuse_retrieval_results(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            semantic_weight=0.1,
            keyword_weight=0.9,
        )

        self.assertEqual(
            semantic_heavy[0]["id"],
            1,
        )

        self.assertEqual(
            keyword_heavy[0]["id"],
            2,
        )

    def test_negative_semantic_weight_raises_value_error(self):
        """Negative semantic weights must be rejected."""

        with self.assertRaises(ValueError):
            fuse_retrieval_results(
                semantic_results=[],
                keyword_results=[],
                semantic_weight=-0.1,
            )

    def test_negative_keyword_weight_raises_value_error(self):
        """Negative keyword weights must be rejected."""

        with self.assertRaises(ValueError):
            fuse_retrieval_results(
                semantic_results=[],
                keyword_results=[],
                keyword_weight=-0.1,
            )

    def test_both_zero_weights_raise_value_error(self):
        """
        Both weights cannot be zero because that would produce
        a meaningless hybrid score.
        """

        with self.assertRaises(ValueError):
            fuse_retrieval_results(
                semantic_results=[],
                keyword_results=[],
                semantic_weight=0.0,
                keyword_weight=0.0,
            )

    def test_keyword_none_score_is_supported(self):
        """
        A keyword result with a None score should not cause
        fusion to fail and should receive a zero keyword score.
        """

        keyword_results = [
            {
                "id": 1,
                "score": None,
                "content": "keyword result",
            },
        ]

        results = fuse_retrieval_results(
            semantic_results=[],
            keyword_results=keyword_results,
        )

        self.assertEqual(
            len(results),
            1,
        )

        self.assertEqual(
            results[0]["keyword_score"],
            0.0,
        )

        self.assertEqual(
            results[0]["hybrid_score"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()