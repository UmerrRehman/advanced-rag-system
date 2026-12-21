
import ollama

from chunking import split_into_chunks
from embeddings import create_embeddings
from pdf_loader import load_pdf_text
from vectordb import (
    collection_has_chunks,
    connect_to_qdrant,
    save_chunks,
    search_chunks,
)


ANSWER_MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"


def main():

    question = input("Enter your question: ")

    client = connect_to_qdrant()

    if collection_has_chunks(client):
        print("chunks already exist.")
    else:
        print("first process.")
        pages = load_pdf_text()
        chunks = split_into_chunks(pages)
        chunk_texts = [chunk["text"] for chunk in chunks]
        vectors = create_embeddings(chunk_texts)
        save_chunks(client, chunks, vectors)

    
    question_vectors = create_embeddings([question])
    question_vector = question_vectors[0]


    results = search_chunks(client, question_vector)

    
    context = ""

    for result in results:
        context = context + result + "\n\n"


    response = ollama.chat(
        model=ANSWER_MODEL,
        messages=[
            {
                "role": "user",
                "content": f"""
                Context:
                {context}

                Question:
                {question}

                answer according to the context.
                """
            }
        ]
    )

    print("\nAnswer:")
    print(response["message"]["content"])


    client.close()

if __name__ == "__main__":
    main()
