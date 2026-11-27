"""Start the MCP server as a subprocess over stdio, list tools, call both. Prints what it got."""
import asyncio, json, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def main():
    params = StdioServerParameters(command=sys.executable, args=["-m", "numbercheck.mcp_server"], cwd=str(ROOT))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])
            res = await s.call_tool("find_indicator", {"phrase": "life expectancy", "k": 2})
            print("find_indicator ->", res.content[0].text[:200].replace("\n", " "))
            res = await s.call_tool("check_claim", {"text": "In 2020, life expectancy in Japan was 84.6 years."})
            v = json.loads(res.content[0].text)
            print("check_claim -> status:", v["status"], "| official:", v["official_value"], v["official_year"], v["indicator_id"])


asyncio.run(main())
