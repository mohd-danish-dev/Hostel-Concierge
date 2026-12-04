"""MCP client side. Each specialist is an MCP client that loads ONLY its allow-listed tools.

- MCPConnection keeps one stdio session to the MCP server alive in a background thread
  (so a sync app like Streamlit can use it).
- SpecialistToolbox filters tools by the allow-list, hides reserved args (guest_id, dry_run)
  from the schema the model sees, and injects guest_id from GuestContext on every call.
"""
import asyncio
import copy
import json
import os
import sys
import threading

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from core import policy
from core.context import RESERVED_ARGS, GuestContext
from core.settings import ROOT


def server_python() -> str:
    """Python used to start the MCP server: the project's .venv if present, else the current interpreter.
    Avoids 'No module named mcp' when the app was started by a global streamlit/pytest."""
    for cand in (ROOT / ".venv" / "bin" / "python", ROOT / ".venv" / "Scripts" / "python.exe"):
        if cand.exists():
            return str(cand)
    return sys.executable


class ToolNotAllowed(Exception):
    pass


class MCPConnection:
    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self.session: ClientSession | None = None
        asyncio.run_coroutine_threadsafe(self._runner(), self._loop)
        if not self._ready.wait(timeout=60):
            raise RuntimeError("MCP server did not start within 60s")
        if self._error:
            raise RuntimeError(f"MCP server failed to start: {self._error}")

    async def _runner(self):
        self._stop = asyncio.Event()
        params = StdioServerParameters(
            command=server_python(), args=["-m", "mcp_server.server"], cwd=str(ROOT),
            env={**os.environ, "PYTHONPATH": str(ROOT)})
        try:
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    self.session = s
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as e:  # noqa: BLE001
            self._error = e
            self._ready.set()

    def _run(self, coro, timeout=60):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)

    def list_tools(self):
        return self._run(self.session.list_tools()).tools

    def call_tool(self, name: str, args: dict) -> dict:
        res = self._run(self.session.call_tool(name, args))
        if getattr(res, "structuredContent", None):
            sc = res.structuredContent
            return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
        text = "".join(getattr(c, "text", "") for c in res.content)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"status": "error" if res.isError else "ok", "message": text}

    def close(self):
        if self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)


_shared: MCPConnection | None = None


def shared_connection() -> MCPConnection:
    global _shared
    if _shared is None:
        _shared = MCPConnection()
    return _shared


class SpecialistToolbox:
    """The tool set one specialist gets. Built from the MCP server's list, filtered by allow-list."""

    def __init__(self, agent: str, conn: MCPConnection, ctx: GuestContext):
        self.agent, self.conn, self.ctx = agent, conn, ctx
        self.allowed = policy.allowlist(agent)
        self.specs: dict[str, dict] = {}
        self.server_params: dict[str, set] = {}
        for t in conn.list_tools():
            if t.name not in self.allowed:
                continue  # allow-list: other agents' tools are never even loaded
            schema = copy.deepcopy(t.inputSchema or {"type": "object", "properties": {}})
            self.server_params[t.name] = set(schema.get("properties", {}))
            for k in RESERVED_ARGS:
                schema.get("properties", {}).pop(k, None)
                if k in schema.get("required", []):
                    schema["required"].remove(k)
            self.specs[t.name] = {"name": t.name, "description": (t.description or "").strip(), "parameters": schema}

    def tool_specs(self) -> list[dict]:
        return list(self.specs.values())

    def call(self, name: str, args: dict, dry_run: bool = False) -> dict:
        if name not in self.allowed or name not in self.specs:
            raise ToolNotAllowed(f"{self.agent} is not allowed to use tool '{name}'")
        server_params = self.server_params[name]
        clean = {k: v for k, v in (args or {}).items() if k in server_params and k not in RESERVED_ARGS}
        if "guest_id" in server_params:
            clean["guest_id"] = self.ctx.guest_id  # injected from context, never from the model
        if "dry_run" in server_params:
            clean["dry_run"] = dry_run
        return self.conn.call_tool(name, clean)
