from typing import TypeVar

from langchain_ollama import ChatOllama


MODEL_NAME = "qwen3:8b"

SchemaT = TypeVar("SchemaT")

_llm: ChatOllama | None = None

_structured_llm_cache: dict[type, object] = {}


def get_llm() -> ChatOllama:
    """
    Return the shared ChatOllama instance for Qwen3-8B.

    The instance is created lazily on the first call and reused
    for subsequent calls.
    """

    global _llm

    if _llm is None:
        _llm = ChatOllama(model=MODEL_NAME)

    return _llm


def get_structured_llm(
    schema: type[SchemaT],
    include_raw: bool = False,
):
    """
    Return a cached structured-output LLM for the given schema.

    A separate structured-output wrapper is cached for each schema.
    """

    cache_key = (schema, include_raw)

    if cache_key not in _structured_llm_cache:
        _structured_llm_cache[cache_key] = get_llm().with_structured_output(
            schema,
            include_raw=include_raw,
        )

    return _structured_llm_cache[cache_key]


def close_llm() -> None:
    """
    Close the synchronous HTTP client used by ChatOllama.

    This function is intended for synchronous application/test code.

    The async client is intentionally not closed here because closing
    it requires awaiting its async close() method.
    """

    global _llm

    if _llm is None:
        _structured_llm_cache.clear()
        return

    client = getattr(_llm, "_client", None)

    if client is not None:
        client.close()

    _structured_llm_cache.clear()
    _llm = None


async def aclose_llm() -> None:
    """
    Close both synchronous and asynchronous HTTP clients used by
    ChatOllama.

    This function is intended for asynchronous application code.
    """

    global _llm

    if _llm is None:
        _structured_llm_cache.clear()
        return

    client = getattr(_llm, "_client", None)
    async_client = getattr(_llm, "_async_client", None)

    if client is not None:
        client.close()

    if async_client is not None:
        await async_client.close()

    _structured_llm_cache.clear()
    _llm = None