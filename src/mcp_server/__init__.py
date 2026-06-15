"""MCP (Model Context Protocol) server exposing this project's primitives
as tools that AI assistants — Claude Desktop, Cursor, Claude Code,
Continue, etc. — can call directly.

Tools exposed:
  - query_corpus(question, year_start, year_end, topic_ids) → cited answer
  - list_runs() → which runs are available on disk
  - get_run_info(run_id) → metadata for a specific run

Launch via stdio (the standard MCP transport):
    python -m src.mcp_server

For Claude Desktop, drop the snippet in claude_desktop_config.json:
    {
      "mcpServers": {
        "research-synthesis": {
          "command": "/path/to/.venv312/bin/python",
          "args": ["-m", "src.mcp_server"],
          "cwd": "/path/to/computational-research-synthesis"
        }
      }
    }
"""

from src.mcp_server.server import mcp

__all__ = ["mcp"]
