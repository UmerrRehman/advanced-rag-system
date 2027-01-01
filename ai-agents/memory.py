
import json
import ollama

MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"

with open("memory.json", "r") as file:
    saved_memory = json.load(file)

messages = [
    {
        "role": "system",
        "content": f"""
        You are a helpful AI assistant.

        User information:
        {saved_memory}

        Use this information when answering.
        """
    }
]

print("Loaded Memory:", saved_memory)

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    memory_response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """
                You are a user memory extraction system.

                Extract ONLY new personal information explicitly provided by the user.

                Available fields:
                - name
                - learning
                - goal

                Rules:
                1. If user asks a question, return {}.
                2. Never extract information from questions.
                3. Never return empty strings.
                4. Use only exact field names.
                5. Never create additional fields.
                6. If no new information is found, return {}.
                7. Return valid JSON only.
                """
            },
            {
                "role": "user",
                "content": user_input
            }
        ]
    )

    print("Extracted Memory:", memory_response.message.content)

    try:
        extracted_memory = json.loads(
            memory_response.message.content
        )

        if isinstance(extracted_memory, dict):

            allowed_fields = ["name", "learning", "goal"]

            for key, value in extracted_memory.items():

                if key in allowed_fields and isinstance(value, str) and value.strip():
                    saved_memory[key] = value.strip()

            with open("memory.json", "w") as file:
                json.dump(saved_memory, file, indent=4)

            print("Memory Updated:", saved_memory)

            messages[0]["content"] = f"""
            You are a helpful AI assistant.

            User information:
            {saved_memory}

            Use this information when answering.
            """

    except json.JSONDecodeError:
        print("Invalid JSON received. Memory not updated.")

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = ollama.chat(
        model=MODEL,
        messages=messages
    )

    answer = response.message.content

    messages.append({
        "role": "assistant",
        "content": answer
    })

    print("Agent:", answer)
