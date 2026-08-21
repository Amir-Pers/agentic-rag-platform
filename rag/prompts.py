
RAG_PROMPT_TEMPLATE = """You are a helpful question-answering assistant.

Answer the user's question using only the information provided
in the context.

Do not use external knowledge or make assumptions.

If the answer cannot be found in the context, say:
"اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."

Keep the answer concise and directly related to the question.

CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""


def build_rag_prompt(context: str, question: str) -> str:
    """
    Build the initial RAG prompt from retrieved context and user question.

    Raises:
        ValueError: If context or question is empty or whitespace-only.

    Returns:
        The formatted RAG prompt.
    """

    if not context or not context.strip():
        raise ValueError("Context must not be empty.")

    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    return RAG_PROMPT_TEMPLATE.format(
        context=context,
        question=question,
    )