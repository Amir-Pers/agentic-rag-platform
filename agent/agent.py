from __future__ import annotations

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from agent.tools.text2sql_tools import TEXT2SQL_TOOLS
from agent.tools.sql_tools import SQL_TOOLS
from agent.tools.rag_tools import RAG_TOOLS
from agent.tools.date_tools import DATE_TOOLS
from agent.tools.weather_tools import WEATHER_TOOLS
from agent.tools.generic_tools import GENERIC_TOOLS
from agent.prompts import HOTEL_AGENT_SYSTEM_PROMPT, GENERIC_AGENT_SYSTEM_PROMPT
from agent.config import (
    AGENT_LLM_API_BASE_URL,
    AGENT_LLM_API_KEY,
    AGENT_LLM_MODEL,
    AGENT_LLM_PROVIDER,
)
from agent.openai_compatible import create_openai_compatible_llm


def create_hotel_agent(
    provider: str | None = None,
    model: str | None = None,
):
    """
    Create the hotel LangChain agent.

    If provider/model are not provided,
    values are loaded from environment configuration.
    """

    provider = provider or AGENT_LLM_PROVIDER
    model = model or AGENT_LLM_MODEL

    if provider == "ollama":
        llm = ChatOllama(
            model=model,
        )

    elif provider in {"openai", "openrouter", "api"}:
        llm = create_openai_compatible_llm(
            model=model,
            base_url=AGENT_LLM_API_BASE_URL,
            api_key=AGENT_LLM_API_KEY,
        )

    else:
        raise ValueError(
            f"Unsupported agent LLM provider: {provider}"
        )

    return create_agent(
        model=llm,
        tools=(
            RAG_TOOLS
            + WEATHER_TOOLS
            + DATE_TOOLS
            + SQL_TOOLS
            + TEXT2SQL_TOOLS
        ),
        system_prompt=HOTEL_AGENT_SYSTEM_PROMPT,
    )


def create_generic_agent(
    provider: str | None = None,
    model: str | None = None,
):
    """
    Create a domain-agnostic agent for testing generalization: same
    underlying RAG/DB logic, but with neutral tool names/descriptions
    and no hotel-specific system prompt or identity.
    """

    provider = provider or AGENT_LLM_PROVIDER
    model = model or AGENT_LLM_MODEL
    
    if provider == "ollama":
        llm = ChatOllama(
            model=model,
        )

    elif provider in {"openai", "openrouter", "api"}:
        llm = create_openai_compatible_llm(
            model=model,
            base_url=AGENT_LLM_API_BASE_URL,
            api_key=AGENT_LLM_API_KEY,
        )

    else:
        raise ValueError(
            f"Unsupported agent LLM provider: {provider}"
        )

    return create_agent(
        model=llm,
        tools=WEATHER_TOOLS + DATE_TOOLS + GENERIC_TOOLS,
        system_prompt=GENERIC_AGENT_SYSTEM_PROMPT,
    )