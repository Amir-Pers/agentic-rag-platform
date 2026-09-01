"""
Manually inspect a real Qwen3-8B response through LangChain.

This script sends a new question to Qwen3-8B using ChatOllama
and prints the generated response for manual inspection.

Run with:

    python -m rag.tests.phase8.inspect_langchain_llm
"""

from rag.generation.llm import get_llm


def main():
    question = (
        "اگر مهمانی ساعت ۱۰ شب به هتل برسد، "
        "چه نکته‌ای درباره پذیرش ۲۴ ساعته می‌توان گفت؟"
    )

    llm = get_llm()

    response = llm.invoke(question)

    print("=" * 80)
    print("Qwen3-8B LangChain Response")
    print("=" * 80)
    print()
    print(f"Question:\n{question}")
    print()
    print(f"Response:\n{response.content}")
    print()


if __name__ == "__main__":
    main()