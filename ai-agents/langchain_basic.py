
from langchain_ollama import ChatOllama

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser

from langchain_core.tools import tool

from langchain.agents import create_agent

llm = ChatOllama(
    model="hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
    temperature=0
)

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words."
)

parser = StrOutputParser()

chain = prompt | llm | parser

@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@tool
def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

tools = [add_numbers, multiply_numbers]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful assistant. Use tools for calculations."
)

chat_history = []

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Chat ended.")
        break

    chat_history.append({
        "role": "user",
        "content": user_input
    })

    result = agent.invoke({
        "messages": chat_history
    })

    chat_history = result["messages"]

    print("\nAgent:", chat_history[-1].content)
