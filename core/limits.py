"""Per-request limits: model calls per agent and runs per tool. Both stop with a clear message."""
from collections import Counter

from core import policy


class LimitExceeded(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class RequestLimits:
    """One instance per guest request (kept across an approval pause/resume)."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or policy.limits()
        self.model_caps = cfg.get("model_calls", {})
        self.tool_caps = cfg.get("tool_calls", {})
        self.model_used = Counter()
        self.tool_used = Counter()

    def count_model_call(self, agent: str) -> None:
        cap = int(self.model_caps.get(agent, 5))
        self.model_used[agent] += 1
        if self.model_used[agent] > cap:
            raise LimitExceeded(
                f"Stopped: the {agent} agent reached its limit of {cap} model calls for this request. "
                "Nothing more was done. Please try again or rephrase.")

    def count_tool_call(self, agent: str, tool: str) -> None:
        cap = int(self.tool_caps.get(tool, self.tool_caps.get("default", 3)))
        self.tool_used[(agent, tool)] += 1
        if self.tool_used[(agent, tool)] > cap:
            raise LimitExceeded(
                f"Stopped: the tool '{tool}' (used by {agent}) reached its limit of {cap} runs for this request. "
                "Nothing more was done.")
