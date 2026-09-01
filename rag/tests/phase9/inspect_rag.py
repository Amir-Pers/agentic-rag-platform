"""
Inspect the real end-to-end RAG pipeline.

This script:
- Uses the real hotel documents already stored in PostgreSQL + pgvector.
- Generates query embeddings with BGE-M3.
- Retrieves real document chunks.
- Builds the RAG prompt.
- Generates an answer with Qwen3-8B.
- Saves the questions, retrieved context, and generated answers to a TXT file.

Run with:

    python -m rag.tests.phase9.inspect_rag

The output file is:

    rag/tests/phase9/output/rag_inspection.txt
"""

from pathlib import Path

from rag.retrieval.semantic_search import retrieve_semantic
from rag.generation.prompts import build_rag_prompt
from rag.generation.llm import get_llm


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_FILE = OUTPUT_DIR / "rag_inspection.txt"


QUESTIONS = [
    {
        "type": "Factual",
        "question": "ساعت ورود استاندارد هتل چه زمانی است؟",
    },
    {
        "type": "Numerical",
        "question": "لغو رایگان رزرو معمولاً تا چند ساعت قبل از ورود امکان‌پذیر است؟",
    },
    {
        "type": "Date/Time",
        "question": "اگر مهمان ساعت ۱۰ شب به هتل برسد، آیا پذیرش فعال است؟",
    },
    {
        "type": "Multi-piece",
        "question": (
            "برای ورود به هتل چه مدارکی لازم است و آیا برای پذیرش "
            "سپرده‌ای از مهمان دریافت می‌شود؟"
        ),
    },
    {
        "type": "Unanswerable",
        "question": "هتل چند اتاق دارد؟",
    },
]


def build_context(results: list[dict]) -> str:
    """
    Convert retrieved chunks into the context used by the RAG prompt.
    """

    return "\n\n".join(
        result["content"]
        for result in results
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    llm = get_llm()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        file.write(
            "Real End-to-End RAG Inspection\n"
            + "=" * 80
            + "\n\n"
        )

        for index, item in enumerate(QUESTIONS, start=1):
            question_type = item["type"]
            question = item["question"]

            results = retrieve_semantic(
                query=question,
                top_k=5,
            )

            context = build_context(results)

            prompt = build_rag_prompt(
                context=context,
                question=question,
            )

            response = llm.invoke(prompt)

            file.write(
                f"QUERY {index} — {question_type}\n"
                + "-" * 80
                + "\n"
            )

            file.write(
                f"Question:\n{question}\n\n"
            )

            file.write(
                "Retrieved Results:\n"
                + "-" * 80
                + "\n"
            )

            for rank, result in enumerate(results, start=1):
                file.write(
                    f"Rank: {rank}\n"
                    f"ID: {result['id']}\n"
                    f"Distance: {result['distance']}\n"
                    f"Source: {result['source']}\n"
                    f"Page: {result['page']}\n"
                    f"Section: {result['section']}\n\n"
                    f"Content:\n{result['content']}\n\n"
                    + "=" * 80
                    + "\n"
                )

            file.write(
                "\nRAG Answer:\n"
                + "-" * 80
                + "\n"
                f"{response.content}\n\n"
                + "=" * 80
                + "\n\n"
            )

    print(f"RAG inspection completed.")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()