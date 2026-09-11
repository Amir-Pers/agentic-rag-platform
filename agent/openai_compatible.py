from __future__ import annotations

from langchain_openai import ChatOpenAI


def create_openai_compatible_llm(
    model: str,
    base_url: str,
    api_key: str,
) -> ChatOpenAI:
    if not base_url:
        raise ValueError(
            "AGENT_LLM_API_BASE_URL is not configured."
        )

    if not api_key:
        raise ValueError(
            "AGENT_LLM_API_KEY is not configured."
        )

    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
    )