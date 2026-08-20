"""
Manually inspect a real Qwen3-8B response.

This script sends a prompt to Qwen3-8B through Ollama and prints
the generated response for manual inspection.

Run with:

    python -m rag.tests.phase8.inspect_llm
"""

from rag.llm import generate_text


def main():
    prompt = "در یک جمله کوتاه بگو هتل چیست؟"

    response = generate_text(prompt)

    print("=" * 80)
    print("Qwen3-8B Response")
    print("=" * 80)
    print()
    print(response)
    print()


if __name__ == "__main__":
    main()