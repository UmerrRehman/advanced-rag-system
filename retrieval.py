
import embeddings

from query_rewriter import rewrite_query
from vectordb import search_chunks


def retrieve_with_multi_query(
    client,
    question,
    model,
    collection_name,
    candidate_limit=20,
    rewrite_count=3
):

    rewritten_queries = rewrite_query(
        question,
        model,
        count=rewrite_count
    )

    queries = []

    queries.append(question)

    for query in rewritten_queries:
        queries.append(query)

    fused = {}

    for query in queries:

        dense_vector = embeddings.create_query_embedding(query)

        sparse_vector = embeddings.create_sparse_query_embedding(query)

        results = search_chunks(
            client,
            dense_vector,
            sparse_vector,
            collection_name,
            limit=candidate_limit
        )

        rank = 1

        for chunk in results:

            key = (chunk["page"], chunk["text"])

            if key not in fused:

                fused[key] = {
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "retrieval_score": 0.0
                }

            score = 1 / (60 + rank)

            fused[key]["retrieval_score"] += score

            rank += 1

    ranked_chunks = list(fused.values())

    ranked_chunks.sort(
        key=lambda chunk: chunk["retrieval_score"],
        reverse=True
    )

    return queries, ranked_chunks[:candidate_limit]
