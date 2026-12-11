"""Track a LangGraph agent calling the remote Floo MCP server.

Floo lets an agent build and run production web apps (hosting, Postgres,
auth, scheduled jobs and storage), managed through its MCP server. This
example points the same MultiServerMCPClient setup as mcp_client.py at
Floo's hosted Streamable HTTP endpoint instead of the local weather server,
so agentwatch records the LLM and Floo tool calls of a real remote MCP
server. See https://getfloo.com/docs/guides/mcp

Prerequisites:
    - FLOO_KEY: a Floo API key, sent as a Bearer token.
    - OPENAI_API_KEY: for the ChatOpenAI model below.
    Put both in a .env file (or export them) before running:

        poetry run python examples/mcp/floo_example.py

Note: the "streamable_http" transport needs a current
langchain-mcp-adapters release; the version pinned in pyproject.toml
(^0.0.11) only speaks SSE/stdio, so upgrade it before running this
example.
"""

import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

logging.basicConfig(level=logging.DEBUG)

load_dotenv()
model = ChatOpenAI(model="gpt-4o")


async def main():
    import agentwatch  # noqa: F401  (importing it enables tracking)

    floo_key = os.environ.get("FLOO_KEY")
    if not floo_key:
        raise SystemExit(
            "Set FLOO_KEY to your Floo API key "
            "(see https://getfloo.com/docs/guides/mcp)."
        )

    client = MultiServerMCPClient(
        {
            "floo": {
                "url": "https://api.getfloo.com/mcp",
                "transport": "streamable_http",
                "headers": {"Authorization": f"Bearer {floo_key}"},
            }
        }
    )
    tools = await client.get_tools()
    agent = create_react_agent(model, tools)
    floo_response = await agent.ainvoke(
        {"messages": "List my Floo apps and summarize what each one is."}
    )
    print(floo_response)
    # Keep the process alive so the calls can be inspected in the
    # agentwatch UI; press Ctrl-C to exit.
    await asyncio.sleep(999999)


if __name__ == "__main__":
    asyncio.run(main())
