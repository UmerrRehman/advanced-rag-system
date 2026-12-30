
import ollama

MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"


# -------------------------
# 1. Tools with Validation
# -------------------------

def add_numbers(a: int, b: int) -> int:

    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("Both arguments must be integers")

    return a + b


def multiply_numbers(a: int, b: int) -> int:

    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("Both arguments must be integers")

    return a * b


def subtract_numbers(a: int, b: int) -> int:

    if not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("Both arguments must be integers")

    return a - b


# -------------------------
# 2. User Task
# -------------------------

user_task = """
Add 10 and 20.
Multiply the result by 5.
Subtract 30 from the result.
"""


# -------------------------
# 3. Planning Phase
# -------------------------

planning_messages = [
    {
        "role": "system",
        "content": """
        You are a Planning Agent.

        Break the user's task into numbered steps.
        Keep the correct order.
        Do not execute calculations.
        Only create a plan.
        """
    },
    {
        "role": "user",
        "content": user_task
    }
]


plan_response = ollama.chat(
    model=MODEL,
    messages=planning_messages
)

plan = plan_response.message.content

print("\n========== AGENT PLAN ==========")
print(plan)


# -------------------------
# 4. Controlled Execution Plan
# -------------------------

execution_steps = [
    {
        "operation": "add",
        "value": 10,
        "second_value": 20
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


# -------------------------
# 5. Execution State
# -------------------------

current_result = None


# -------------------------
# 6. Execution Phase
# -------------------------

print("\n========== EXECUTION ==========")

for index, step in enumerate(execution_steps):

    print(f"\nStep {index + 1}")
    
    operation = step["operation"]

    try:

        if operation == "add":

            current_result = add_numbers(
                step["value"],
                step["second_value"]
            )

        elif operation == "multiply":

            current_result = multiply_numbers(
                current_result,
                step["value"]
            )

        elif operation == "subtract":

            current_result = subtract_numbers(
                current_result,
                step["value"]
            )

        else:

            raise ValueError("Unknown operation")

        print("Operation:", operation)
        print("Status: success")
        print("Observation:", current_result)

    except (ValueError, TypeError) as error:

        print("Status: error")
        print("Error:", error)
        break

else:

    # -------------------------
    # 7. Final Answer
    # -------------------------

    print("\n========== FINAL ANSWER ==========")
    print("Final Result:", current_result)
