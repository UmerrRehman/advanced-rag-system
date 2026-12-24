
import embeddings
from main import ACTIVE_COLLECTION
from vectordb import connect_to_qdrant, search_chunks

golden = [
    ("What is artificial intelligence?", 3),
    ("What are bits and bytes?", 13),
    ("What should be checked in data before training?", 18),
    ("What is machine learning?", 23),
    ("How does a model learn when examples have target labels?", 28),
    ("How can we find groups in data without labels?", 33),
    ("What does each unit in a neural network do?", 38),
    ("Which tasks does NLP include?", 43),
    ("What is a large language model?", 48),
    ("Can prompting alone guarantee correct answers?", 53),
    ("Why are embeddings useful?", 58),
    ("What is Retrieval-Augmented Generation?", 63),
    ("What does an API contract describe?", 78),
    ("What does deployment involve?", 83),
    ("Why do we need a baseline?", 93),
]

client = connect_to_qdrant()
hits, mrr = 0, 0

for question, correct_page in golden:
    results = search_chunks(
        client,
        embeddings.create_query_embedding(question),
        embeddings.create_sparse_query_embedding(question),
        ACTIVE_COLLECTION,
        limit=5,
    )
    pages = [int(r.split(":", 1)[0].split()[1]) for r in results]

    if correct_page in pages:
        hits += 1
        mrr += 1 / (pages.index(correct_page) + 1)
    else:
        print("MISS:", question, "| mile pages:", pages)

print("Hit@5:", round(hits / len(golden), 2))
print("MRR:", round(mrr / len(golden), 2))
client.close()
