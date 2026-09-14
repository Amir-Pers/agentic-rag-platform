from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


TEXT2SQL_LLM_PROVIDER = os.getenv(
    "TEXT2SQL_LLM_PROVIDER",
    "openrouter",
)

TEXT2SQL_LLM_MODEL = os.getenv(
    "TEXT2SQL_LLM_MODEL",
    "z-ai/glm-5.3-flash",
)

TEXT2SQL_LLM_API_BASE_URL = os.getenv(
    "TEXT2SQL_LLM_API_BASE_URL",
    "https://openrouter.ai/api/v1",
)

TEXT2SQL_LLM_API_KEY = os.getenv(
    "TEXT2SQL_LLM_API_KEY",
    "",
)

TEXT2SQL_MAX_QUERY_LENGTH = int(
    os.getenv("TEXT2SQL_MAX_QUERY_LENGTH", "4000")
)

TEXT2SQL_MAX_JOINS = int(
    os.getenv("TEXT2SQL_MAX_JOINS", "5")
)

TEXT2SQL_MAX_REPAIR_ATTEMPTS = int(
    os.getenv("TEXT2SQL_MAX_REPAIR_ATTEMPTS", "1")
)