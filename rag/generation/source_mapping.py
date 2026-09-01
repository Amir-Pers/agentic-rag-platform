from rag.core.response_schemas import RAGSource


def build_sources(
    used_chunk_ids: list[int],
    retrieved_chunks: list[dict],
) -> list[RAGSource]:
    """
    Map LLM-selected chunk IDs to source metadata from retrieved chunks.

    Args:
        used_chunk_ids:
            Chunk IDs selected by the LLM as supporting the answer.

        retrieved_chunks:
            Chunks returned by the retrieval layer.

    Returns:
        A list of RAGSource objects in the same order as used_chunk_ids,
        without duplicate chunk IDs.

    Raises:
        ValueError:
            If a selected chunk ID was not present in the retrieved chunks.
    """

    if not used_chunk_ids:
        return []

    chunks_by_id = {
        chunk["id"]: chunk
        for chunk in retrieved_chunks
    }

    sources = []
    seen_ids = set()

    for chunk_id in used_chunk_ids:
        if chunk_id in seen_ids:
            continue

        if chunk_id not in chunks_by_id:
            raise ValueError(
                f"Chunk ID {chunk_id} was not retrieved."
            )

        chunk = chunks_by_id[chunk_id]

        sources.append(
            RAGSource(
                chunk_id=chunk["id"],
                document_id=chunk["document_id"],
                chunk_index=chunk["chunk_index"],
                source=chunk["source"],
                page=chunk["page"],
                section=chunk["section"],
                content=chunk["content"],
            )
        )

        seen_ids.add(chunk_id)

    return sources