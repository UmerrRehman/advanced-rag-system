
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

llm = ChatOllama(
    model="hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M",
    temperature=0
)

@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

tools = [add]

llm = llm.bind_tools(tools)

def agent(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(MessagesState)

builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges("agent", tools_condition)

builder.add_edge("tools", "agent")

graph = builder.compile()

result = graph.invoke({
    "messages": [
        {"role": "user", "content": "What is 10 + 20?"}
    ]
})

print(result["messages"][-1].content)
