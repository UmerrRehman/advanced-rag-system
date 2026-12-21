import ollama


EMBEDDING_MODEL = "nomic-embed-text"


def create_embeddings(texts):
    """Ask the local Ollama embedding model for one vector per text."""
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return response["embeddings"]
