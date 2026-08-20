import ollama


MODEL_NAME = "qwen3:8b"


def generate_text(prompt: str) -> str:
    """
    Generate text using the Qwen3-8B model through Ollama.

    Raises:
        ValueError: If the prompt is empty or contains only whitespace.

    Returns:
        Generated text as a string.
    """

    if not prompt or not prompt.strip():
        raise ValueError

    response = ollama.generate(
        model=MODEL_NAME,
        prompt=prompt,
    )

    return response["response"]