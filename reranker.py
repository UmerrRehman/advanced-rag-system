
from fastembed.rerank.cross_encoder import TextCrossEncoder


RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

reranker = None


def rerank_chunks(question, chunks, limit=5):

    global reranker

    if len(chunks) == 0:
        return []

    if reranker is None:

        reranker = TextCrossEncoder(
            model_name=RERANKER_MODEL
        )

    documents = []

    for chunk in chunks:
        documents.append(chunk["text"])

    scores = list(
        reranker.rerank(question, documents)
    )

    ranked_chunks = []

    for index in range(len(chunks)):

        chunk = chunks[index]
        score = scores[index]

        chunk_result = {
            "page": chunk["page"],
            "text": chunk["text"],
            "rerank_score": float(score)
        }

        ranked_chunks.append(chunk_result)

    ranked_chunks.sort(
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )

    return ranked_chunks[:limit]
