## Phase 8 — LLM Configuration

The answer-generation layer uses Qwen3-8B through Ollama.

### Model

- Model: `qwen3:8b`
- Runtime: Ollama
- LangChain integration: `langchain-ollama`
- LangChain class: `ChatOllama`

### Ollama

The model is installed locally and can be verified with:

    ollama list

The model can be started manually with:

    ollama run qwen3:8b

### Python Dependencies

The project uses:

- `langchain`
- `langchain-ollama`
- `ollama`

The LangChain Ollama integration is used for application-level
interaction with Qwen3-8B.

### LLM Interface

The RAG layer exposes the model through:

    get_llm() -> ChatOllama

This keeps LLM initialization separate from prompt construction
and retrieval.

### Prompt

The initial RAG prompt follows a grounded-answering strategy.

The model is instructed to:

1. Answer using only the provided context.
2. Avoid introducing information that is not present in the context.
3. State that there is not enough information when the answer
   cannot be found in the provided context.

### Validation

Basic generation was tested successfully with Qwen3-8B.

The prompt behavior was also tested with two cases:

- A question whose answer exists in the context.
- A question whose answer does not exist in the context.

The model correctly answered the first question from the context
and reported insufficient information for the second question.

### Inspection

The prompt behavior can be inspected with:

    python -m rag.tests.phase8.inspect_prompt