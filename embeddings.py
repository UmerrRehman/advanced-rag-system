import ollama
from fastembed import SparseTextEmbedding


EMBEDDING_MODEL = "nomic-embed-text"





def create_embeddings(texts):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=["search_document: " + text for text in texts]
    )

    return response["embeddings"]



def create_query_embedding(question):

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input="search_query: " + question
    )

    return response["embeddings"][0]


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