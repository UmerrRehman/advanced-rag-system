
import re
import ollama

from pdf_loader import load_pdf_text
from chunking import split_into_chunks

from embeddings import (
    create_embeddings,
    create_sparse_embeddings
)

from retrieval import retrieve_with_multi_query
from reranker import rerank_chunks

from vectordb import (
    connect_to_qdrant,
    collection_has_chunks,
    save_chunks
)


ANSWER_MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"

ACTIVE_COLLECTION = "ai_learning_hybrid_v2"

ACTIVE_PDF = "data/ai_learning.pdf"


def build_context(chunks):

    context = ""
    sources = {}

    for index, chunk in enumerate(chunks, start=1):

        source_id = "S" + str(index)

        page = chunk["page"]
        text = chunk["text"]

        sources[source_id] = {
            "page": page,
            "text": text
        }

        context += f"[{source_id}] Page {page}\n{text}\n\n"

    return context, sources


def report_citations(answer, sources):

    print("\nCitation Report:")

    citation_ids = re.findall(r"\[S\d+\]", answer)

    if not citation_ids:
        print("No citations found!")
        return

    for citation in citation_ids:

        source_id = citation.replace("[", "").replace("]", "")

        if source_id in sources:
            print(source_id, "is a valid citation.")
        else:
            print(source_id, "is an invalid citation.")

    print("\nSource Pages:")

    for citation in set(citation_ids):

        source_id = citation.replace("[", "").replace("]", "")

        if source_id in sources:
            page = sources[source_id]["page"]
            print(source_id, "-> Page", page)


def main():

    client = connect_to_qdrant()

    try:

        if collection_has_chunks(client, ACTIVE_COLLECTION):

            print("Saved PDF chunks are being used.")

        else:

            print("Processing PDF...")

            pages = load_pdf_text(ACTIVE_PDF)

            chunks = split_into_chunks(pages)

            chunk_texts = []

            for chunk in chunks:
                chunk_texts.append(chunk["text"])

            print("Total chunks:", len(chunks))

            print("Creating Dense Embeddings...")

            dense_vectors = create_embeddings(chunk_texts)

            print("Creating Sparse Embeddings...")

            sparse_vectors = create_sparse_embeddings(chunk_texts)

            save_chunks(
                client,
                chunks,
                dense_vectors,
                sparse_vectors,
                ACTIVE_COLLECTION
            )

        while True:

            question = input("\nEnter your question (or exit): ")

            if question.strip().lower() == "exit":

                print("Program closed!")
                break

            if not question.strip():
                continue

            queries, candidates = retrieve_with_multi_query(
                client,
                question,
                ANSWER_MODEL,
                ACTIVE_COLLECTION,
                candidate_limit=20
            )

            print("\nSearch Queries:")

            for query in queries:
                print("-", query)

            results = rerank_chunks(
                question,
                candidates,
                limit=5
            )

            print("\nReranked chunks:", len(results))

            if not results:

                print("Sorry! Information not found in PDF.")
                continue

            print("\nRetrieved Results:")

            for result in results:

                print(
                    "Page:",
                    result["page"],
                    "->",
                    result["text"][:150].replace("\n", " ")
                )

            context, sources = build_context(results)

            response = ollama.chat(

                model=ANSWER_MODEL,

                options={
                    "temperature": 0
                },

                messages=[

                    {
                        "role": "system",

                      "content": """
You are a PDF question answering assistant.

Rules:

1. Answer only using the PDF context.
2. Do not use your own knowledge.
3. Every answer must include source citations.
4. Citation format must be exactly [S1] or [S2].
5. Never write Source ID: S1.
6. Add citation at the end of every factual sentence.
7. Use only source IDs provided in the context.
8. If information is not available, say:
   Sorry, this information is not available in the PDF.

Example answer:
Structured data follows a fixed format. [S1]
Unstructured data has no fixed format. [S2]
"""
                    },

                    {
                        "role": "user",

                        "content": f"""
                        PDF Context:

                        {context}

                        Question:

                        {question}
                        """
                    }

                ]
            )

            answer = response["message"]["content"]

            print("\nAnswer:")
            print(answer)

            report_citations(answer, sources)

    finally:

        client.close()


if __name__ == "__main__":

    main()
