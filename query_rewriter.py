
import ollama


def rewrite_query(question, model, count=3):

    response = ollama.chat(

        model=model,

        options={
            "temperature": 0
        },

        messages=[

            {
                "role": "system",
                "content": f"""
                Create {count} different search queries.

                Keep the same meaning.

                Write one query per line.

                Do not answer the question.
                Do not add explanations.
                """
            },

            {
                "role": "user",
                "content": question
            }

        ]
    )

    answer = response["message"]["content"]

    lines = answer.split("\n")

    rewritten_queries = []

    for line in lines:

        query = line.strip()

        if query:

            rewritten_queries.append(query)

    return rewritten_queries[:count]
