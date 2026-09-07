from rag.core.config import (
    RERANKER_MODEL,
    RERANKER_PROVIDER,
)

from rag.reranker.base import BaseReranker
from rag.reranker.bge import BGEReranker
from rag.reranker.jina import JinaReranker
from rag.reranker.llama_cpp import LlamaCppClient
from rag.reranker.none import NoOpReranker
from rag.reranker.openai_compatible import (
    OpenAICompatibleReranker,
    OpenAICompatibleRerankerClient,
)


SUPPORTED_RERANKERS = {
    "bge",
    "jina",
    "api",
    "none",
}


def get_reranker(
    engine: str = RERANKER_PROVIDER,
) -> BaseReranker:
    """
    Create and return the configured reranker.

    Supported engines:

        - bge
        - jina
        - api
        - none

    Args:
        engine:
            Reranker engine name.

    Returns:
        A BaseReranker implementation.

    Raises:
        ValueError:
            If the requested engine is unsupported.
    """

    if engine not in SUPPORTED_RERANKERS:
        raise ValueError(
            f"Unsupported reranker engine: {engine}"
        )

    if engine == "none":
        return NoOpReranker()

    if engine == "bge":
        client = LlamaCppClient(
            base_url="http://127.0.0.1:8081",
            timeout=120,
        )

        return BGEReranker(
            client=client,
        )

    if engine == "jina":
        client = LlamaCppClient(
            base_url="http://127.0.0.1:8082",
            timeout=120,
        )

        return JinaReranker(
            client=client,
        )

    if engine == "api":
        client = OpenAICompatibleRerankerClient()

        return OpenAICompatibleReranker(
            client=client,
            model=RERANKER_MODEL,
        )

    raise ValueError(
        f"Unsupported reranker engine: {engine}"
    )