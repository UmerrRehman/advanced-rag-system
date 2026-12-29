
import os
import json
import time
import ollama

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel

from deepeval.models import DeepEvalBaseLLM
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    HallucinationMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric
)
from deepeval.test_case import LLMTestCase

from main import ANSWER_MODEL, ACTIVE_COLLECTION, build_context
from retrieval import retrieve_with_multi_query
from reranker import rerank_chunks
from vectordb import connect_to_qdrant


load_dotenv()


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model_name = "openai/gpt-oss-120b"
        self.client = Groq(
            api_key=os.getenv("GROQ_API_KEY"),
            max_retries=5
        )

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name

    def generate(self, prompt: str, schema: BaseModel = None):

        if schema:
            prompt += "\nReturn JSON matching this schema:\n"
            prompt += json.dumps(schema.model_json_schema())

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"} if schema else {"type": "text"}
        )

        answer = response.choices[0].message.content

        return schema(**json.loads(answer)) if schema else answer

    async def a_generate(self, prompt: str, schema: BaseModel = None):
        return self.generate(prompt, schema)


GOLDEN_QUESTIONS = [
    {
        "question": "What is artificial intelligence?",
        "expected_answer": "Artificial intelligence enables machines to perform tasks that normally require human intelligence."
    },
    {
        "question": "What is machine learning?",
        "expected_answer": "Machine learning allows computers to learn patterns from data."
    }
]


TOP_K = 5


def main():

    judge = GroqJudge()

    metrics = [
        FaithfulnessMetric(model=judge),
        AnswerRelevancyMetric(model=judge),
        HallucinationMetric(model=judge),
        ContextualPrecisionMetric(model=judge),
        ContextualRecallMetric(model=judge)
    ]

    client = connect_to_qdrant()

    try:
        for item in GOLDEN_QUESTIONS:

            question = item["question"]

            _, candidates = retrieve_with_multi_query(
                client,
                question,
                ANSWER_MODEL,
                ACTIVE_COLLECTION,
                candidate_limit=20
            )

            chunks = rerank_chunks(
                question,
                candidates,
                limit=TOP_K
            )

            if not chunks:
                continue

            context, _ = build_context(chunks)

            response = ollama.chat(
                model=ANSWER_MODEL,
                messages=[{
                    "role": "user",
                    "content": f"""
                    Answer using only this context:

                    Context:
                    {context}

                    Question:
                    {question}
                    """
                }],
                options={"temperature": 0}
            )

            retrieved_contexts = [
                chunk["text"] for chunk in chunks
            ]

            test_case = LLMTestCase(
                input=question,
                actual_output=response["message"]["content"],
                expected_output=item["expected_answer"],
                retrieval_context=retrieved_contexts,
                context=retrieved_contexts
            )

            print("\nEvaluation:")

            for metric in metrics:

                metric.measure(test_case)

                print(
                    f"{type(metric).__name__}: "
                    f"{float(metric.score):.2f}"
                )

                time.sleep(5)

    finally:
        client.close()


if __name__ == "__main__":
    main()
