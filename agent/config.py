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