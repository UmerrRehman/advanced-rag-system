
import ollama

MODEL = "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"

MAX_ITERATIONS = 5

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
# 2. Available Tools
# -------------------------

tools = [
    add_numbers,
    multiply_numbers,
    subtract_numbers
]


# -------------------------
# 3. User Task
# -------------------------

user_task = """
Add 10 and 20.
Multiply the result by 5.
Subtract 30 from the result.
"""


# -------------------------
# 4. Planning Phase
# -------------------------

planning_messages = [
    {
        "role": "system",
        "content": """
        You are a Planning Agent.

        Break the user's task into clear,
        numbered steps in the correct order.

        Do not execute calculations.
        Only create the plan.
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
# 5. Execution Phase
# -------------------------

messages = [
    {
        "role": "system",
        "content": """
        You are an Execution Agent.

        Follow the provided plan in order.

        Rules:
        1. Use tools for all calculations.
        2. Use previous tool results in next operations.
        3. Never invent results.
        4. Do not repeat completed calculations.
        5. If a tool returns an error, try valid arguments.
        6. Give the final answer when all steps are complete.
        """
    },
    {
        "role": "user",
        "content": f"""
        User Task:
        {user_task}

        Execution Plan:
        {plan}

        Execute this plan step by step.
        """
    }
]


# -------------------------
# 6. Agent Loop
# -------------------------

for iteration in range(MAX_ITERATIONS):

    print(f"\n========== ITERATION {iteration + 1} ==========")

    response = ollama.chat(
        model=MODEL,
        messages=messages,
        tools=tools
    )

    if response.message.tool_calls:

        messages.append(response.message)

        for tool in response.message.tool_calls:

            name = tool.function.name
            arguments = tool.function.arguments

            print("\nAction:", name)
            print("Arguments:", arguments)

            # -------------------------
            # Tool Execution
            # -------------------------

            try:

                if name == "add_numbers":
                    result = add_numbers(**arguments)

                elif name == "multiply_numbers":
                    result = multiply_numbers(**arguments)

                elif name == "subtract_numbers":
                    result = subtract_numbers(**arguments)

                else:
                    raise ValueError("Unknown tool")

                tool_status = "success"

            except (ValueError, TypeError) as error:

                result = f"Tool Error: {error}"
                tool_status = "error"

            # -------------------------
            # Observation
            # -------------------------

            print("Status:", tool_status)
            print("Observation:", result)

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": str(result)
            })

    else:

        print("\n========== FINAL ANSWER ==========")
        print(response.message.content)
        break

else:

    print("\nMaximum iterations reached!")
