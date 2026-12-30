"""
Client MCP : lance le serveur d'outils (stdio), découvre ses outils et les appelle.

Si le serveur ne démarre pas, `available` vaut False et l'agent continue avec les CG
seules, en le signalant.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_SCRIPT = os.path.join(ROOT, "tools", "mcp_server.py")


def _server_env() -> Dict[str, str]:
    """Environnement du serveur, sans les clés d'API : il n'en a pas besoin."""
    return {k: v for k, v in os.environ.items() if not k.upper().endswith(("KEY", "TOKEN", "SECRET"))}


class MCPToolbox:
    def __init__(self, command: Optional[str] = None, args: Optional[List[str]] = None):
        self.command, self.args = command or sys.executable, args or [SERVER_SCRIPT]
        self.error: Optional[str] = None
        self._stack = AsyncExitStack()
        self._session = None
        self._tools: List[Any] = []

    async def __aenter__(self) -> "MCPToolbox":
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(command=self.command, args=self.args, env=_server_env())
            read, write = await self._stack.enter_async_context(stdio_client(params))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._tools = list((await session.list_tools()).tools)
            self._session = session
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            await self._close()
        return self

    async def _close(self) -> None:
        try:
            await self._stack.aclose()
        except Exception:
            pass

    async def __aexit__(self, *exc_info) -> None:
        self._session = None
        await self._close()

    @property
    def available(self) -> bool:
        return self._session is not None

    @property
    def names(self) -> List[str]:
        return [t.name for t in self._tools]

    def tool_schemas(self) -> List[dict]:
        """Outils découverts, au format « function calling » OpenAI."""
        return [{"type": "function", "function": {
            "name": t.name, "description": " ".join((t.description or "").split()),
            "parameters": _slim(t.input_schema)}} for t in self._tools]

    async def call(self, name: str, arguments: Dict[str, Any]) -> str:
        if self._session is None:
            return json.dumps({"erreur": "Serveur MCP indisponible."}, ensure_ascii=False)
        try:
            res = await self._session.call_tool(name, arguments)
            return "\n".join(c.text for c in res.content if getattr(c, "text", None)) or "{}"
        except Exception as exc:
            return json.dumps({"erreur": f"Échec de {name} : {exc}"}, ensure_ascii=False)


def _slim(schema: Any) -> Any:
    """Retire les `title` générés par Pydantic (jetons inutiles à chaque appel)."""
    if isinstance(schema, dict):
        return {k: _slim(v) for k, v in schema.items() if not (k == "title" and isinstance(v, str))}
    if isinstance(schema, list):
        return [_slim(v) for v in schema]
    return schema
