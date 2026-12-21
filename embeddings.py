import ollama


EMBEDDING_MODEL = "nomic-embed-text"


def create_embeddings(texts):
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return response["embeddings"]
