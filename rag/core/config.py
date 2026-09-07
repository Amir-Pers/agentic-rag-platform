from pathlib import Path

import environ


BASE_DIR = Path(__file__).resolve().parents[2]

env = environ.Env()
env.read_env(BASE_DIR / ".env")


EMBEDDING_PROVIDER = env("EMBEDDING_PROVIDER", default="ollama")
EMBEDDING_MODEL = env("EMBEDDING_MODEL", default="bge-m3")
EMBEDDING_DIMENSION = env.int("EMBEDDING_DIMENSION", default=1024)

# API keys and base URLs for embedding providers
EMBEDDING_API_BASE_URL = env(
    "EMBEDDING_API_BASE_URL",
    default="",
)

EMBEDDING_API_KEY = env(
    "EMBEDDING_API_KEY",
    default="",
)


LLM_PROVIDER = env("LLM_PROVIDER", default="ollama")
LLM_MODEL = env("LLM_MODEL", default="qwen3:8b")

LLM_API_BASE_URL = env(
    "LLM_API_BASE_URL",
    default="",
)

LLM_API_KEY = env(
    "LLM_API_KEY",
    default="",
)


# Grounding 
GROUNDING_ENABLED = env.bool(
    "GROUNDING_ENABLED",
    default=True,
)

GROUNDING_PROVIDER = env(
    "GROUNDING_PROVIDER",
    default="ollama",
)

GROUNDING_MODEL = env(
    "GROUNDING_MODEL",
    default="qwen3:8b",
)

GROUNDING_API_BASE_URL = env(
    "GROUNDING_API_BASE_URL",
    default="",
)

GROUNDING_API_KEY = env(
    "GROUNDING_API_KEY",
    default="",
)