"""
Unit tests for the reranker service.

The service is responsible for selecting the appropriate
reranker implementation.

Supported engines:

    - bge
    - jina
    - none

Run with:

    python -m unittest rag.tests.phase12.test_reranker_service -v
"""

import unittest

from rag.reranker.bge import BGEReranker
from rag.reranker.jina import JinaReranker
from rag.reranker.none import NoOpReranker
from rag.reranker.service import get_reranker


class TestRerankerService(unittest.TestCase):

    def test_none_engine(self):
        reranker = get_reranker("none")

        self.assertIsInstance(
            reranker,
            NoOpReranker,
        )

    def test_bge_engine(self):
        reranker = get_reranker("bge")

        self.assertIsInstance(
            reranker,
            BGEReranker,
        )

    def test_jina_engine(self):
        reranker = get_reranker("jina")

        self.assertIsInstance(
            reranker,
            JinaReranker,
        )

    def test_unsupported_engine(self):
        with self.assertRaises(ValueError):
            get_reranker("invalid")

    def test_empty_engine(self):
        with self.assertRaises(ValueError):
            get_reranker("")


if __name__ == "__main__":
    unittest.main()