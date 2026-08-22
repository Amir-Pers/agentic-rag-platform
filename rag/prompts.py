
RAG_PROMPT_TEMPLATE = """You are a helpful question-answering assistant.

Answer the user's question using only the information provided
in the context.

You may perform simple, direct logical reasoning over the facts
stated in the context.

Do not introduce any external knowledge or facts that are not
stated in the context.

For each retrieved chunk, a unique CHUNK_ID is provided.

The `used_chunk_ids` field must contain only the IDs of chunks
from the provided context that were actually used to formulate
the answer.

If the answer genuinely cannot be derived from the context even
with simple reasoning, say:
"اطلاعات کافی برای پاسخ به این سؤال در اسناد موجود نیست."

For an unanswerable question, return an empty list for
`used_chunk_ids`.

Keep the answer concise and directly related to the question.

CONTEXT:

{context}

QUESTION:

{question}
"""


def build_rag_context(results: list[dict]) -> str:
    """
    Build source-aware context from retrieved chunks.
    """

    if not results:
        raise ValueError("Results must not be empty.")

    chunks = []

    for result in results:
        chunks.append(
            f"""[CHUNK_ID: {result["id"]}]
Source: {result["source"]}
Page: {result["page"]}
Section: {result["section"]}

{result["content"]}"""
        )

    return "\n\n".join(chunks)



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