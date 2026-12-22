
import ollama

from chunking import split_into_chunks

from embeddings import (
    create_embeddings,
    create_sparse_embeddings,
    create_sparse_query_embedding
)

from pdf_loader import load_pdf_text

from vectordb import (
    collection_has_chunks,
    connect_to_qdrant,
    save_chunks,
    search_chunks
)


ANSWER_MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"

ACTIVE_COLLECTION = "ai_learning_hybrid"

ACTIVE_PDF = "data/ai_learning.pdf"


def main():

    client = connect_to_qdrant()

    try:

        if collection_has_chunks(client, ACTIVE_COLLECTION):

            print(
                f"Saved chunks from {ACTIVE_COLLECTION} are being used."
            )

        else:

            print("Processing PDF...")

            pages = load_pdf_text(ACTIVE_PDF)

            chunks = split_into_chunks(pages)

            chunk_texts = [
                chunk["text"] for chunk in chunks
            ]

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

            question = input(
                "\nEnter your question (or type exit): "
            )

            if question.lower() == "exit":

                print("Program closed!")
                break

            dense_question_vector = create_embeddings(
                [question]
            )[0]

            sparse_question_vector = create_sparse_query_embedding(
                question
            )

            results = search_chunks(
                client,
                dense_question_vector,
                sparse_question_vector,
                ACTIVE_COLLECTION,
                
            )

            if not results:

                print(
                    "\nSorry! This information is not available in the PDF."
                )

                continue

            context = ""

            for result in results:

                context += result + "\n\n"

            response = ollama.chat(
                model=ANSWER_MODEL,

                messages=[
                    {
                        "role": "system",

                        "content": """
                        You are a PDF question answering assistant.

                        Rules:
                        1. Answer only using the provided PDF context.
                        2. Do not use your own general knowledge.
                        3. If the context does not contain the answer,
                           clearly say:
                           "Sorry, this information is not available in the PDF."
                        4. Never invent information.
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

            print("\nAnswer:")

            print(response["message"]["content"])

    finally:

        client.close()


if __name__ == "__main__":

    main()
