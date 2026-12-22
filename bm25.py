
from fastembed import SparseTextEmbedding

bm25_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

chunks = [
    "Python is used for Machine Learning.",
    "FastAPI is a Python web framework.",
    "Artificial Intelligence is a branch of computer science."
]

sparse_vectors = list(bm25_model.passage_embed(chunks))

for index, vector in enumerate(sparse_vectors):

    print(f"\nChunk {index + 1}")

    print("Indices:", vector.indices)
    print("Values:", vector.values)
