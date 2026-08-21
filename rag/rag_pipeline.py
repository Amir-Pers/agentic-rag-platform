from rag.llm import get_llm
from rag.prompts import build_rag_prompt
from rag.retrieval import retrieve


def answer_question(question: str, top_k: int = 5) -> str:
    """
    Retrieve relevant context and generate an answer with Qwen3-8B.

    Pipeline:

        Question
            ↓
        Retrieval
            ↓
        Context
            ↓
        RAG Prompt
            ↓
        Qwen3-8B
            ↓
        Answer

    Raises:
        ValueError: If the question is empty or whitespace-only.

    Returns:
        The generated answer as a string.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    results = retrieve(
        query=question,
        top_k=top_k,
    )

    context = "\n\n".join(
        result["content"]
        for result in results
    )

    prompt = build_rag_prompt(
        context=context,
        question=question,
    )

    llm = get_llm()

    response = llm.invoke(prompt)

    return response.content