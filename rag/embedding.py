"""
BGE-M3 embedding service.

This module generates text embeddings using BGE-M3 through Ollama.
"""


import ollama


MODEL_NAME = "bge-m3"


def embed_text(text: str) -> list[float]:
    """
    Generate a BGE-M3 embedding for the given text.
    """

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    response = ollama.embed(
        model=MODEL_NAME,
        input=text,
    )

    return response["embeddings"][0]