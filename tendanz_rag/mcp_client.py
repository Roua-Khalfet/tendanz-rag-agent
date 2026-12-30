"""
Client MCP côté agent : lance le serveur (stdio) et expose ses outils comme des
fonctions appelables par le LLM.

Si le serveur MCP n'est pas joignable, l'agent fonctionne quand même (mode dégradé
sans outil métier) : on ne bloque jamais la réponse RAG.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MCP_SERVER_SCRIPT = os.path.join(HERE, "tools", "mcp_server.py")


class MCPToolbox:
    """Ouvre une session MCP stdio et exécute les outils."""

    def __init__(self, command: Optional[str] = None, args: Optional[List[str]] = None):
        self.command = command or sys.executable
        self.args = args or [MCP_SERVER_SCRIPT]
        self._cm = None
        self._session = None
        self._tools: List[dict] = []
        self.error: Optional[str] = None

    async def __aenter__(self):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(command=self.command, args=self.args, env=dict(os.environ))
            self._cm = stdio_client(params)
            self._read, self._write = await self._cm.__aenter__()
            self._session = ClientSession(self._read, self._write)
            await self._session.__aenter__()
            await self._session.initialize()
            res = await self._session.list_tools()
            self._tools = [
                {
                    "name": t.name,
                    "description": (t.description or "").strip(),
                    "input_schema": t.inputSchema,
                }
                for t in res.tools
            ]
        except Exception as exc:  # mode dégradé
            self.error = str(exc)
            self._tools = []
        return self

    async def __aexit__(self, *exc_info):
        try:
            if self._session:
                await self._session.__aexit__(*exc_info)
            if self._cm:
                await self._cm.__aexit__(*exc_info)
        except Exception:
            pass

    @property
    def available(self) -> bool:
        return self._session is not None

    def tool_schemas(self) -> List[dict]:
        """Format OpenAI tool calling."""
        return [
            {"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}}
            for t in self._tools
        ]

    async def call(self, name: str, arguments: Dict[str, Any]) -> str:
        if not self._session:
            return json.dumps({"error": "Serveur MCP indisponible."})
        try:
            res = await self._session.call_tool(name, arguments or {})
            parts = []
            for c in res.content:
                txt = getattr(c, "text", None)
                if txt:
                    parts.append(txt)
            return "\n".join(parts) if parts else json.dumps({"result": "ok"})
        except Exception as exc:
            return json.dumps({"error": f"Échec de l'outil {name} : {exc}"})
