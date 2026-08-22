import ollama
from langchain_ollama import ChatOllama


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


def get_llm() -> ChatOllama:
    """
    Create a LangChain ChatOllama instance for Qwen3-8B.

    Returns:
        Configured ChatOllama instance.
    """

    return ChatOllama(model=MODEL_NAME)


def get_structured_llm(schema):
    """
    Create a LangChain ChatOllama instance configured
    to return structured output according to the given schema.
    """

    llm = get_llm()

    return llm.with_structured_output(schema)