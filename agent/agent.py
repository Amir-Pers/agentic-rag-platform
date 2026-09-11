from __future__ import annotations

from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from agent.tools.sql_tools import SQL_TOOLS
from agent.tools.rag_tools import RAG_TOOLS
from agent.tools.date_tools import DATE_TOOLS
from agent.tools.weather_tools import WEATHER_TOOLS
from agent.prompts import HOTEL_AGENT_SYSTEM_PROMPT
from agent.config import (
    AGENT_LLM_MODEL,
    AGENT_LLM_PROVIDER,
)


def create_hotel_agent():
    """
    Create the hotel LangChain agent.
    """

    if AGENT_LLM_PROVIDER != "ollama":
        raise ValueError(
            f"Unsupported agent LLM provider: "
            f"{AGENT_LLM_PROVIDER}"
        )

    llm = ChatOllama(
        model=AGENT_LLM_MODEL,
    )

    return create_agent(
        model=llm,
        tools=SQL_TOOLS + RAG_TOOLS + WEATHER_TOOLS + DATE_TOOLS,
        system_prompt=HOTEL_AGENT_SYSTEM_PROMPT,
    )