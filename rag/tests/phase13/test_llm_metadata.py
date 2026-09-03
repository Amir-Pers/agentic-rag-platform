"""
RAG Test: LLM Metadata
This test verifies that the LLM response includes the expected metadata attributes.

Run with:
    python -m rag.tests.phase13.test_llm_metadata
"""

from rag.generation.llm import get_llm


def main() -> None:
    llm = get_llm()

    response = llm.invoke(
        "در یک جمله کوتاه بگو هتل چیست؟"
    )

    print("=" * 80)
    print("RESPONSE TYPE")
    print("=" * 80)
    print(type(response))

    print()
    print("=" * 80)
    print("RESPONSE")
    print("=" * 80)
    print(response)

    print()
    print("=" * 80)
    print("USAGE METADATA")
    print("=" * 80)
    print(getattr(response, "usage_metadata", None))

    print()
    print("=" * 80)
    print("RESPONSE METADATA")
    print("=" * 80)
    print(getattr(response, "response_metadata", None))

    print()
    print("=" * 80)
    print("ADDITIONAL KWARGS")
    print("=" * 80)
    print(getattr(response, "additional_kwargs", None))


if __name__ == "__main__":
    main()