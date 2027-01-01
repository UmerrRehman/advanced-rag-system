# AI Agents

Small Python examples for building AI agents with Ollama, LangChain, LangGraph, and the Model Context Protocol (MCP). The examples use the local Ollama model `hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M` by default.

## Examples

| File | What it demonstrates |
| --- | --- |
| `dynamic_planning.py` | Ask the model to turn a task into a JSON execution plan. |
| `planing_agent.py` | Generate a plan, then execute a fixed sequence of validated arithmetic operations. |
| `toolCalling.py` | Let the model request arithmetic tools and run them in a loop. |
| `langchain_basic.py` | Build a LangChain prompt chain and a tool-using chat agent with conversation history. |
| `langhraph.py` | Build a LangGraph agent that can call an arithmetic tool. |
| `memory.py` | Store selected user details in `memory.json` and use them in chat. |
| `mcp_server.py` | Start a local MCP calculator server and call its `add` tool through an MCP client. |

Each script is a separate example and can be run on its own.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- The model configured in each script available in Ollama

Install the Python packages used by the examples:

```bash
pip install ollama langchain langchain-ollama langchain-core langgraph mcp
```

## Run an example

From this directory, run a script with Python:

```bash
python dynamic_planning.py
python planing_agent.py
python toolCalling.py
python langchain_basic.py
python langhraph.py
python mcp_server.py
```

`langchain_basic.py` and `memory.py` start interactive chats. Enter `exit` to stop. `memory.py` expects a `memory.json` file in the current working directory, for example:

```json
{
  "name": "",
  "learning": "",
  "goal": ""
}
```

The scripts are learning examples. Review their prompts and tool behavior before adapting them for other tasks.
