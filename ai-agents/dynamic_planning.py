
import ollama
import json

MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"

user_task = "Add 10 and 20, then multiply the result by 5, then subtract 30."

response = ollama.chat(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": """
            You are a planning agent.

            Convert the user's task into a JSON plan.

            Return only valid JSON in this format:

            {
                "steps": [
                    {
                        "operation": "add",
                        "a": 10,
                        "b": 20
                    },
                    {
                        "operation": "multiply",
                        "value": 5
                    },
                    {
                        "operation": "subtract",
                        "value": 30
                    }
                ]
            }

            Rules:
            - Use only add, multiply, subtract.
            - For the first operation use a and b.
            - For later operations use value.
            - Do not include markdown.
            """
        },
        {
            "role": "user",
            "content": user_task
        }
    ]
)

plan_text = response.message.content

print("LLM Generated Plan:")
print(plan_text)
