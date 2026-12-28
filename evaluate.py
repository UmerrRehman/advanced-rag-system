
import embeddings
from main import ACTIVE_COLLECTION, ANSWER_MODEL
from reranker import rerank_chunks
from retrieval import retrieve_with_multi_query
from vectordb import connect_to_qdrant, search_chunks


GOLDEN_QUESTIONS = [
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


def evaluate(client, method):

    hits = 0
    mrr = 0

    for question, expected_page in GOLDEN_QUESTIONS:

        if method == "single":
            results = search_chunks(
                client,
                embeddings.create_query_embedding(question),
                embeddings.create_sparse_query_embedding(question),
                ACTIVE_COLLECTION,
                limit=5
            )

        else:
            _, candidates = retrieve_with_multi_query(
                client, question, ANSWER_MODEL,
                ACTIVE_COLLECTION, candidate_limit=20
            )

            if method == "rerank":
                results = rerank_chunks(question, candidates, limit=5)
            else:
                results = candidates[:5]

        pages = [int(item["page"]) for item in results]

        if expected_page in pages:
            hits += 1
            mrr += 1 / (pages.index(expected_page) + 1)

    total = len(GOLDEN_QUESTIONS)

    return hits / total, mrr / total


def main():

    client = connect_to_qdrant()

    try:
        for method in ["single", "multi", "rerank"]:

            hit, mrr = evaluate(client, method)

            print(method, "Hit@5:", round(hit, 2), "MRR:", round(mrr, 2))

    finally:
        client.close()


if __name__ == "__main__":
    main()
