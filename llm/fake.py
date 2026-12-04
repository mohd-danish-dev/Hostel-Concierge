"""Scripted fake LLM for tests and the 'limit stops a loop' demo. No model needed."""
from llm.base import LLMClient, LLMResponse, ToolCall


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, script=None, model: str = "fake"):
        super().__init__(model, "native")
        self.script = list(script or [])
        self.calls: list[dict] = []

    def chat(self, system, messages, tools):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tools": [t["name"] for t in tools]})
        step = self.script.pop(0) if self.script else "Done."
        if callable(step):
            step = step(messages)
        if isinstance(step, LLMResponse):
            return step
        if isinstance(step, tuple):  # ("tool_name", {args})
            return LLMResponse(tool_calls=[ToolCall(name=step[0], args=step[1])])
        return LLMResponse(text=str(step))


class LoopingLLM(LLMClient):
    """Always calls the same tool again. Used to demo that limits stop a runaway loop."""
    provider = "loop"

    def __init__(self, model: str = "loop", tool: str | None = None):
        super().__init__(model, "native")
        self.tool = tool

    def chat(self, system, messages, tools):
        name = self.tool or (tools[0]["name"] if tools else "none")
        if name.startswith("ask_"):
            return LLMResponse(tool_calls=[ToolCall(name=name, args={"instruction": "Check the menu again."})])
        return LLMResponse(tool_calls=[ToolCall(name=name, args={})])
