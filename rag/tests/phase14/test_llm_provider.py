"""
LLM Provider Test

This test verifies that the OpenAI-compatible LLM provider can:

1. Create a configured LLM provider.
2. Generate a normal text response.
3. Generate a structured RAGLLMResponse.
4. Return valid answer and used_chunk_ids fields.

The test output is saved to:

    rag/tests/phase14/output/test_llm_provider.txt

Run with:

    python -m rag.tests.phase14.test_llm_provider
"""

from pathlib import Path

from rag.core.response_schemas import RAGLLMResponse
from rag.generation.llm.service import get_llm_provider

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "output"
    / "test_llm_provider.txt"
)


def write_output(content: str) -> None:
    """Write test output to the phase 14 output file."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    provider = get_llm_provider()
    output_lines: list[str] = []

    try:
        output_lines.append(
            f"Provider: {type(provider).__name__}"
        )
        output_lines.append(
            f"Model: {provider.model}"
            if hasattr(provider, "model")
            else "Model: unknown"
        )
        output_lines.append("")

        # ---------------------------------------------------------
        # Test 1: Normal LLM generation
        # ---------------------------------------------------------

        llm = provider.get_llm()
        response = llm.invoke(
            "In one short sentence, explain what RAG is."
        )

        output_lines.append("=== Normal LLM Response ===")
        output_lines.append(str(response.content))
        output_lines.append("")

        # ---------------------------------------------------------
        # Test 2: Structured output
        # ---------------------------------------------------------

        structured_llm = provider.get_structured_llm(RAGLLMResponse)

        structured_response = structured_llm.invoke(
            """
You are answering a question using only the provided context.

Context:

[chunk_id=101]
Python is a high-level programming language.

[chunk_id=102]
Django is a web framework written in Python.

[chunk_id=103]
PostgreSQL is a relational database system.

Question:

What is Django?

Return:

* answer: the answer based only on the provided context.
* used_chunk_ids: IDs of the chunks actually used to formulate
  the answer.
"""
        )

        output_lines.append("=== Structured LLM Response ===")
        output_lines.append(f"Type: {type(structured_response).__name__}")
        output_lines.append(f"Response: {structured_response}")
        output_lines.append("")

        # ---------------------------------------------------------
        # Validation
        # ---------------------------------------------------------

        if not isinstance(structured_response, RAGLLMResponse):
            raise TypeError(
                "Structured LLM response is not an instance of RAGLLMResponse."
            )

        if not structured_response.answer.strip():
            raise ValueError("Structured response answer is empty.")

        if not all(
            isinstance(chunk_id, int)
            for chunk_id in structured_response.used_chunk_ids
        ):
            raise TypeError("All used_chunk_ids must be integers.")

        output_lines.append("=== Validation ===")
        output_lines.append("RAGLLMResponse validation: PASSED")
        output_lines.append(f"answer: {structured_response.answer}")
        output_lines.append(f"used_chunk_ids: {structured_response.used_chunk_ids}")
        output_lines.append("")
        output_lines.append("RESULT: PASSED")

    except Exception as exc:
        output_lines.append("")
        output_lines.append("=== ERROR ===")
        output_lines.append(f"{type(exc).__name__}: {exc}")
        output_lines.append("")
        output_lines.append("RESULT: FAILED")
        raise  # re-raise the exception after logging

    finally:
        provider.close()
        write_output("\n".join(output_lines))


if __name__ == "__main__":
    main()