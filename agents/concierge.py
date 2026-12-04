"""Builds the 3 agents and runs a guest session. The delegation happens in SpecialistTool (core/agent_loop.py):
the orchestrator's ONLY tools are ask_booking and ask_kitchen."""
from dataclasses import dataclass, field
from datetime import datetime

from agents import prompts
from core.agent_loop import Agent, Paused, RunContext, SpecialistTool, mcp_tools_for
from core.context import GuestContext
from core.limits import LimitExceeded, RequestLimits
from core.mcp_client import MCPConnection, SpecialistToolbox, shared_connection
from core.settings import env
from core.tracer import Tracer
from llm.base import LLMError
from llm.factory import get_llm
from mcp_server import store


def guest_from_env() -> GuestContext:
    """The 'app' already knows who is logged in (GUEST_ID in .env)."""
    gid = env("GUEST_ID", "G001")
    for g in store.load("guests.json"):
        if g["guest_id"] == gid:
            return GuestContext(guest_id=gid, room=g["room"], name=g["name"])
    return GuestContext(guest_id=gid, room="?", name="Guest")


@dataclass
class Turn:
    reply: str | None = None
    approval: dict | None = None  # set when the conversation is paused for Approve / Reject
    actions: list = field(default_factory=list)
    trace: Tracer | None = None
    stopped: bool = False  # True when a limit stopped the request


class Concierge:
    def __init__(self, guest: GuestContext | None = None, conn: MCPConnection | None = None, llms: dict | None = None):
        self.guest = guest or guest_from_env()
        conn = conn or shared_connection()
        llms = llms or {}
        booking = Agent("booking", prompts.booking_prompt, llms.get("booking") or get_llm("booking"),
                        mcp_tools_for("booking", SpecialistToolbox("booking", conn, self.guest)))
        kitchen = Agent("kitchen", prompts.kitchen_prompt, llms.get("kitchen") or get_llm("kitchen"),
                        mcp_tools_for("kitchen", SpecialistToolbox("kitchen", conn, self.guest)))
        self.specialists = {"booking": booking, "kitchen": kitchen}
        self.orchestrator = Agent("orchestrator", prompts.orchestrator_prompt, llms.get("orchestrator") or get_llm("orchestrator"), {
            "ask_booking": SpecialistTool("ask_booking", "Ask the Booking specialist about the guest's own booking, check-in or checkout.", booking),
            "ask_kitchen": SpecialistTool("ask_kitchen", "Ask the Kitchen specialist about menu, stock, opening hours or to place a food order.", kitchen),
        })
        self.history: list[dict] = []  # short-term memory: ONLY the orchestrator keeps it
        self.max_history = int(env("HISTORY_MAX_MESSAGES", "12"))
        self.pending: dict | None = None

    # ---- public
    def send(self, text: str) -> Turn:
        if self.pending:
            return Turn(reply="Please approve or reject the pending action first.", approval=self.pending["approval"])
        rc = RunContext(guest=self.guest, limits=RequestLimits(), tracer=Tracer())
        rc.trace_name = "chat_" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        rc.tracer.log("guest", "message", text=text)
        messages = self.history[-self.max_history:] + [{"role": "user", "content": text}]
        return self._drive(text, rc, lambda: self.orchestrator.run(messages, rc))

    def decide(self, approved: bool) -> Turn:
        if not self.pending:
            return Turn(reply="There is nothing waiting for approval.")
        p, self.pending = self.pending, None
        rc = p["rc"]
        rc.tracer.log("guest", "decision", approved=approved, action=p["approval"]["summary"])
        return self._drive(p["text"], rc, lambda: self.orchestrator.resume(p["token"], approved, rc))

    def reset(self):
        self.history, self.pending = [], None

    # ---- internals
    def _drive(self, text, rc, step) -> Turn:
        turn = self._step(text, rc, step)
        self._save_trace(text, rc, turn)
        return turn

    def _save_trace(self, text, rc, turn: Turn) -> None:
        """Every chat request is saved to TRACE_DIR (json + txt). A paused request is saved again,
        under the same name, once the guest approves or rejects."""
        if env("SAVE_TRACES", "true").lower() in ("0", "false", "no"):
            return
        status = "WAITING FOR APPROVAL: " + turn.approval["summary"] if turn.approval else f"CONCIERGE: {turn.reply}"
        header = f"GUEST {self.guest.name} (room {self.guest.room}): {text}\n{status}"
        try:
            rc.tracer.save(getattr(rc, "trace_name", "chat"), header=header)
        except OSError:
            pass  # a trace that cannot be written must never break the chat

    def _step(self, text, rc, step) -> Turn:
        try:
            reply = step()
        except Paused as p:
            self.pending = {"token": p.token, "approval": p.approval, "rc": rc, "text": text}
            return Turn(approval=p.approval, actions=list(rc.actions), trace=rc.tracer)
        except LimitExceeded as e:
            rc.tracer.log("system", "limit_stop", message=e.message)
            reply = e.message
            self._remember(text, reply)
            return Turn(reply=reply, actions=list(rc.actions), trace=rc.tracer, stopped=True)
        except LLMError as e:
            rc.tracer.log("system", "llm_error", message=str(e))
            return Turn(reply=f"Sorry, the language model is not available right now ({e}).", trace=rc.tracer)
        except Exception as e:  # never crash the chat
            rc.tracer.log("system", "error", message=repr(e))
            return Turn(reply=f"Sorry, something went wrong: {e}", actions=list(rc.actions), trace=rc.tracer)
        self._remember(text, reply)
        return Turn(reply=reply, actions=list(rc.actions), trace=rc.tracer)

    def _remember(self, user_text, reply):
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
