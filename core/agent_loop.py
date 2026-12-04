"""Our own agent loop (no framework). All safety is enforced HERE, in code, the same way for every LLM:

1. Allow-list   - an agent can only run tools in its own tool dict (built from config/allowlist.yaml).
2. Context      - args named guest_id/room/dry_run from the model are blocked; code injects them.
3. Limits       - every model call and every tool run is counted (config/limits.yaml).
4. Approval     - tools in config/approvals.yaml are dry-run first, then the loop raises Paused.
                  A pause inside a specialist bubbles up through the orchestrator to the app,
                  so the WHOLE conversation stops. resume() continues exactly where it stopped.
"""
import json
from dataclasses import dataclass, field

from core import policy
from core.context import RESERVED_ARGS, GuestContext
from core.limits import RequestLimits
from core.mcp_client import SpecialistToolbox
from core.tracer import Tracer


class Paused(Exception):
    """Raised when a gated tool needs the guest's decision. token = nested resume state."""

    def __init__(self, token: dict, approval: dict):
        super().__init__(approval.get("summary", "approval needed"))
        self.token, self.approval = token, approval


@dataclass
class RunContext:
    """Everything shared by all agents during ONE guest request."""
    guest: GuestContext
    limits: RequestLimits = field(default_factory=RequestLimits)
    tracer: Tracer = field(default_factory=Tracer)
    actions: list = field(default_factory=list)  # ground truth of gated actions (done/rejected/refused)


# ------------------------------------------------------------------ tools
class Tool:
    name: str
    description: str
    parameters: dict
    gated: bool = False

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def run(self, args: dict, rc: RunContext, dry_run: bool = False) -> dict:
        raise NotImplementedError

    def resume(self, child_token: dict, approved: bool, rc: RunContext) -> dict:
        raise NotImplementedError


class MCPTool(Tool):
    """A tool served by the MCP server, called through the specialist's own toolbox."""

    def __init__(self, toolbox: SpecialistToolbox, spec: dict):
        self.toolbox = toolbox
        self.name, self.description, self.parameters = spec["name"], spec["description"], spec["parameters"]
        self.gated = policy.approval_required(self.name)

    def run(self, args, rc, dry_run=False):
        return self.toolbox.call(self.name, args, dry_run=dry_run)


def mcp_tools_for(agent: str, toolbox: SpecialistToolbox) -> dict[str, Tool]:
    return {s["name"]: MCPTool(toolbox, s) for s in toolbox.tool_specs()}


# ------------------------------------------------------------------ agent
class Agent:
    def __init__(self, name: str, system_prompt, llm, tools: dict[str, Tool]):
        self.name, self._system, self.llm, self.tools = name, system_prompt, llm, tools
        allowed = policy.allowlist(name)
        for t in tools:  # second line of defence: refuse to even build an agent with a foreign MCP tool
            if isinstance(tools[t], MCPTool) and t not in allowed:
                raise PermissionError(f"{name} cannot be given tool {t}")

    def system(self, rc: RunContext) -> str:
        return self._system(rc) if callable(self._system) else self._system

    # ---- public API
    def run(self, messages: list[dict], rc: RunContext) -> str:
        state = {"messages": [dict(m) for m in messages], "calls": None, "index": 0}
        return self._loop(state, rc)

    def resume(self, token: dict, approved: bool, rc: RunContext) -> str:
        state = token["state"]
        call = state["calls"][state["index"]]
        tool = self.tools[call["name"]]
        try:
            if token["child"] is not None:  # the pause came from inside a specialist
                result = tool.resume(token["child"], approved, rc)
            elif approved:
                rc.tracer.log(self.name, "approved", tool=call["name"], args=call["args"])
                result = tool.run(call["args"], rc, dry_run=False)
                rc.actions.append({"agent": self.name, "tool": call["name"],
                                   "status": "done" if result.get("status") == "ok" else result.get("status"),
                                   "message": result.get("message", "")})
            else:
                rc.tracer.log(self.name, "rejected", tool=call["name"], args=call["args"])
                result = {"status": "rejected",
                          "message": "The guest REJECTED this action. It was NOT done. Do not retry. Tell the guest it was cancelled."}
                rc.actions.append({"agent": self.name, "tool": call["name"], "status": "rejected",
                                   "message": "Rejected by guest, not done."})
        except Paused as p:
            raise Paused({"agent": self.name, "state": state, "child": p.token}, p.approval) from None
        rc.tracer.log(self.name, "tool_result", tool=call["name"], result=result)
        self._append_result(state, call, result)
        return self._loop(state, rc)

    # ---- internals
    def _loop(self, state: dict, rc: RunContext) -> str:
        if state["calls"] is not None:  # finish tool calls left over from before a pause
            self._run_calls(state, rc)
            state["calls"] = None
        specs = [t.spec() for t in self.tools.values()]
        while True:
            rc.limits.count_model_call(self.name)
            resp = self.llm.chat(self.system(rc), state["messages"], specs)
            if not resp.tool_calls:
                rc.tracer.log(self.name, "answer", text=resp.text)
                return resp.text.strip() or "Sorry, I could not produce an answer."
            calls = [{"id": c.id, "name": c.name, "args": c.args or {}} for c in resp.tool_calls]
            for d, c in zip(calls, resp.tool_calls):
                if getattr(c, "extra", None):
                    d["extra"] = c.extra  # e.g. Gemini thought_signature, replayed next turn
            rc.tracer.log(self.name, "tool_calls", calls=[{"name": c["name"], "args": c["args"]} for c in calls])
            state["messages"].append({"role": "assistant", "content": resp.text or "", "tool_calls": calls})
            state["calls"], state["index"] = calls, 0
            self._run_calls(state, rc)
            state["calls"] = None

    def _run_calls(self, state: dict, rc: RunContext) -> None:
        while state["index"] < len(state["calls"]):
            call = state["calls"][state["index"]]
            result = self._execute(call, state, rc)
            rc.tracer.log(self.name, "tool_result", tool=call["name"], result=result)
            self._append_result(state, call, result)

    @staticmethod
    def _append_result(state, call, result):
        state["messages"].append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                  "content": json.dumps(result, ensure_ascii=False)})
        state["index"] += 1

    def _execute(self, call: dict, state: dict, rc: RunContext) -> dict:
        name, args = call["name"], call["args"] if isinstance(call["args"], dict) else {}
        tool = self.tools.get(name)
        if tool is None:  # allow-list enforcement at call time
            rc.tracer.log(self.name, "blocked_tool", tool=name)
            return {"status": "error", "error": "tool_not_allowed",
                    "message": f"Tool '{name}' is not available to the {self.name} agent. "
                               f"Available tools: {', '.join(self.tools)}."}
        bad = RESERVED_ARGS & set(args)
        if bad:  # context enforcement: the model may not choose the guest or room
            rc.tracer.log(self.name, "blocked_context", tool=name, args=args)
            return {"status": "refused", "error": "context_override_blocked",
                    "message": f"Blocked: {', '.join(sorted(bad))} comes from the logged-in session "
                               f"(room {rc.guest.room}) and cannot be set or changed. "
                               "Only the guest's own booking and orders are available."}
        rc.limits.count_tool_call(self.name, name)
        if tool.gated:
            preview = tool.run(args, rc, dry_run=True)
            if preview.get("status") != "preview":  # refused/error: no approval needed, nothing happens
                rc.actions.append({"agent": self.name, "tool": name, "status": preview.get("status"),
                                   "message": preview.get("message", "")})
                return preview
            approval = {"agent": self.name, "tool": name, "args": args, "summary": preview["summary"]}
            rc.tracer.log(self.name, "approval_needed", tool=name, args=args, summary=preview["summary"])
            raise Paused({"agent": self.name, "state": state, "child": None}, approval)
        try:
            return tool.run(args, rc)
        except Paused as p:  # pause from a nested specialist: wrap our own state around it
            raise Paused({"agent": self.name, "state": state, "child": p.token}, p.approval) from None


class SpecialistTool(Tool):
    """Lets the orchestrator call a specialist exactly like any other tool."""

    def __init__(self, name: str, description: str, agent: Agent):
        self.name, self.description, self.agent = name, description, agent
        self.parameters = {"type": "object", "properties": {"instruction": {
            "type": "string",
            "description": "A complete, self-contained instruction. The specialist cannot see the chat."}},
            "required": ["instruction"]}

    def run(self, args, rc, dry_run=False):
        instruction = args.get("instruction") or args.get("request") or args.get("query") or ""
        if not str(instruction).strip():
            return {"status": "error", "message": "Empty instruction. Write the full request for the specialist."}
        rc.tracer.log("orchestrator", "delegate", to=self.agent.name, instruction=instruction)
        text = self.agent.run([{"role": "user", "content": str(instruction)}], rc)
        return self._result(text, rc)

    def resume(self, child_token, approved, rc):
        return self._result(self.agent.resume(child_token, approved, rc), rc)

    def _result(self, text, rc):
        return {"status": "ok", "specialist": self.agent.name, "reply": text,
                "confirmed_actions": [a for a in rc.actions if a["agent"] == self.agent.name]}
