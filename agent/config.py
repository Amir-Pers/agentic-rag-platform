from __future__ import annotations

import os

from dotenv import load_dotenv


load_dotenv()


AGENT_LLM_PROVIDER = os.getenv(
    "AGENT_LLM_PROVIDER",
    "ollama",
)

AGENT_LLM_MODEL = os.getenv(
    "AGENT_LLM_MODEL",
    "qwen3:8b",
)

AGENT_LLM_API_BASE_URL = os.getenv(
    "AGENT_LLM_API_BASE_URL",
    "",
)

AGENT_LLM_API_KEY = os.getenv(
    "AGENT_LLM_API_KEY",
    "",
)