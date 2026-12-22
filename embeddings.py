
import ollama
from fastembed import SparseTextEmbedding


EMBEDDING_MODEL = "nomic-embed-text"


def create_embeddings(texts):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return response["embeddings"]


bm25_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)


def create_sparse_embeddings(texts):

    sparse_vectors = list(
        bm25_model.passage_embed(texts)
    )

    return sparse_vectors


def create_sparse_query_embedding(question):

    sparse_vector = list(
        bm25_model.query_embed(question)
    )

    return sparse_vector[0]
