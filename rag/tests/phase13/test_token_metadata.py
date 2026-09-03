"""
Token Metadata Test
This test verifies that the token usage metadata is correctly tracked.

Run with:
    python -m rag.tests.phase13.test_token_metadata
"""
from rag.core.rag_pipeline import answer_question


QUESTION = "آیا آوردن حیوانات خانگی به هتل مجاز است؟"


def main():
    print("=" * 60)
    print("TOKEN METADATA TEST")
    print("=" * 60)

    response = answer_question(
        question=QUESTION,
        reranker="none",
    )

    print("\nANSWER")
    print(response.answer)

    print("\nTOKEN USAGE")

    if response.token_usage is None:
        print("Token usage is not available.")
    else:
        print(f"Input tokens : {response.token_usage.input_tokens}")
        print(f"Output tokens: {response.token_usage.output_tokens}")
        print(f"Total tokens : {response.token_usage.total_tokens}")

    print("\nSOURCES")
    print(f"Number of sources: {len(response.sources)}")


if __name__ == "__main__":
    main()