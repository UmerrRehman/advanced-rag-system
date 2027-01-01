
import asyncio

from mcp.server.fastmcp import FastMCP
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import sys

mcp = FastMCP("Calculator")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

async def main():

    server = StdioServerParameters(
        command=sys.executable,
        args=[__file__, "server"]
    )

    async with stdio_client(server) as (read, write):

        async with ClientSession(read, write) as session:

            await session.initialize()

            tools = await session.list_tools()

            print("Available tools:")
            for tool in tools.tools:
                print(tool.name)

            result = await session.call_tool(
                "add",
                arguments={"a": 10, "b": 20}
            )

            print("\nResult:")
            for item in result.content:
                if hasattr(item, "text"):
                    print(item.text)

if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "server":
        mcp.run(transport="stdio")

    else:
        asyncio.run(main())
