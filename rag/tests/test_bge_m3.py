import ollama


response = ollama.embed(
    model="bge-m3:latest",
    input="این یک متن آزمایشی برای تولید embedding است.",
)

embedding = response["embeddings"][0]

print("Embedding type:", type(embedding))
print("Embedding dimension:", len(embedding))
print("First 5 values:", embedding[:5])