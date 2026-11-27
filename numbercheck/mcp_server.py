"""Minimal MCP server over stdio exposing two tools (same functions as the CLI):

  find_indicator(phrase)  -> candidate indicators with scores and definitions
  check_claim(text)       -> verdicts for every numeric claim found in `text`

Run:  python -m numbercheck.mcp_server      (or the `numbercheck-mcp` script)
Nothing but JSON-RPC is written to stdout.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List

from mcp.server.mcpserver import MCPServer

from .cli import check_text_json, find_json

server = MCPServer("numbercheck", instructions=(
    "Check numeric claims in English text against a World Bank Open Data snapshot (CC BY 4.0; not endorsed by the "
    "World Bank). Returns 'unknown' when a claim cannot be matched."))


@server.tool()
def find_indicator(phrase: str, k: int = 5) -> List[Dict[str, Any]]:
    """Find World Bank indicators matching a metric phrase (e.g. "life expectancy")."""
    return find_json(phrase, k=k)


@server.tool()
def check_claim(text: str, tolerance: float = 0.05, pp_tolerance: float = 2.0) -> List[Dict[str, Any]]:
    """Check numeric claims in `text` against the statistics snapshot; returns one verdict per claim.
    `tolerance` is relative (non-% indicators); `pp_tolerance` is in percentage points (% indicators)."""
    out = check_text_json(text, tolerance=tolerance, pp_tolerance=pp_tolerance)
    return out or [{"status": "unknown", "reason": "no numeric claim found in the text"}]


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
