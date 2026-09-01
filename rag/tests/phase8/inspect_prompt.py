"""
Inspect the RAG prompt with the real Qwen3-8B LangChain model.

This inspection verifies that Qwen:
- Answers questions using the provided context.
- Does not invent information outside the context.
- States when the provided context does not contain enough information.

Run with:

    python -m rag.tests.phase8.inspect_prompt
"""

from pathlib import Path

from rag.generation.llm import get_llm
from rag.generation.prompts import build_rag_prompt


CONTEXT = """
هتل اسپیناس پالاس در تهران قرار دارد.
ساعت ورود استاندارد هتل ۱۴:۰۰ است.
پذیرش هتل به صورت ۲۴ ساعته فعال است.
صبحانه از ساعت ۷:۰۰ تا ۱۰:۳۰ سرو می‌شود.
"""


QUESTIONS = [
    "ساعت ورود استاندارد هتل چه زمانی است؟",
    "هتل چند اتاق دارد؟",
]


OUTPUT_FILE = (
    Path(__file__).resolve().parent
    / "output"
    / "prompt_inspection.txt"
)


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    llm = get_llm()

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        file.write("=" * 80 + "\n")
        file.write("Qwen3-8B RAG Prompt Inspection\n")
        file.write("=" * 80 + "\n\n")

        for index, question in enumerate(QUESTIONS, start=1):
            prompt = build_rag_prompt(
                question=question,
                context=CONTEXT,
            )

            response = llm.invoke(prompt)

            file.write(f"QUERY {index}\n")
            file.write("-" * 80 + "\n")
            file.write(f"Question:\n{question}\n\n")
            file.write(f"Response:\n{response.content}\n\n")
            file.write("=" * 80 + "\n\n")

    print(f"Inspection output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()