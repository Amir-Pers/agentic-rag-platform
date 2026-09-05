from pathlib import Path

import environ


BASE_DIR = Path(__file__).resolve().parents[2]

env = environ.Env()
env.read_env(BASE_DIR / ".env")


EMBEDDING_PROVIDER = env("EMBEDDING_PROVIDER", default="ollama")
EMBEDDING_MODEL = env("EMBEDDING_MODEL", default="bge-m3")
EMBEDDING_DIMENSION = env.int("EMBEDDING_DIMENSION", default=1024)

LLM_PROVIDER = env("LLM_PROVIDER", default="ollama")
LLM_MODEL = env("LLM_MODEL", default="qwen3:8b")