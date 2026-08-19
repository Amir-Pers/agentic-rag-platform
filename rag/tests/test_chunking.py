from unittest import TestCase

from langchain_core.documents import Document

from rag.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_documents,
)


class SplitDocumentsTests(TestCase):

    def test_split_documents_creates_multiple_chunks(self):
        document = Document(
            page_content="This is a test sentence. " * 100,
            metadata={
                "source": "test.pdf",
                "page": 1,
                "section": None,
            },
        )

        chunks = split_documents([document])

        self.assertGreater(len(chunks), 1)

        for chunk in chunks:
            self.assertIsInstance(chunk, Document)
            self.assertTrue(chunk.page_content.strip())

    def test_default_chunk_size(self):
        self.assertEqual(DEFAULT_CHUNK_SIZE, 1000)

    def test_default_chunk_overlap(self):
        self.assertEqual(DEFAULT_CHUNK_OVERLAP, 200)

    def test_chunks_respect_chunk_size(self):
        document = Document(
            page_content="A" * 3000,
            metadata={
                "source": "test.pdf",
                "page": 1,
                "section": None,
            },
        )

        chunks = split_documents([document])

        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 1000)

    def test_chunk_overlap_is_present(self):
        document = Document(
            page_content=" ".join(f"word{i}" for i in range(300)),
            metadata={
                "source": "test.pdf",
                "page": 1,
                "section": None,
            },
        )

        chunks = split_documents([document])

        self.assertGreater(len(chunks), 1)

        first_chunk = chunks[0].page_content
        second_chunk = chunks[1].page_content

        first_words = set(first_chunk.split())
        second_words = set(second_chunk.split())

        self.assertTrue(first_words.intersection(second_words))

    def test_chunks_preserve_metadata(self):
        document = Document(
            page_content="This is a test sentence. " * 100,
            metadata={
                "source": "cancellation_policy.pdf",
                "page": 2,
                "section": "Cancellation Policy",
            },
        )

        chunks = split_documents([document])

        for chunk in chunks:
            self.assertEqual(
                chunk.metadata,
                {
                    "source": "cancellation_policy.pdf",
                    "page": 2,
                    "section": "Cancellation Policy",
                },
            )