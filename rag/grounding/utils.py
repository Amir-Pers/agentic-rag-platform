import re


NOT_FOUND_MESSAGE = (
    "اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."
)


def strip_refusal_sentences(answer: str) -> str:
    """
    Remove every occurrence of the standard "not found" refusal
    sentence from an answer.

    The refusal sentence is a fixed template, not something derived
    from the retrieved context, so a downstream grounding validator
    has nothing in the context to match it against.

    Args:
        answer: The raw answer returned by the RAG LLM.

    Returns:
        The answer with all refusal sentences removed and leftover
        whitespace collapsed. An empty string means the answer was
        refusal-only.
    """

    stripped = answer.replace(
        NOT_FOUND_MESSAGE,
        "",
    )

    stripped = re.sub(
        r"[ \t]+",
        " ",
        stripped,
    )

    stripped = re.sub(
        r"\n{3,}",
        "\n\n",
        stripped,
    )

    return stripped.strip()