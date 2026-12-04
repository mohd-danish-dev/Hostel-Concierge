"""Anthropic (Claude) Messages API."""
import httpx

from core.settings import env
from llm.base import LLMClient, LLMError, LLMResponse, ToolCall


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, model: str, mode: str = "auto"):
        super().__init__(model, mode)
        self.key = env("ANTHROPIC_API_KEY")
        self.timeout = float(env("LLM_TIMEOUT", "120"))

    def _post(self, payload):
        r = httpx.post("https://api.anthropic.com/v1/messages", json=payload, timeout=self.timeout,
                       headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        if r.status_code >= 400:
            raise LLMError(f"anthropic error {r.status_code}: {r.text[:300]}")
        return r.json()

    @staticmethod
    def _convert(messages):
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                    {"type": "tool_use", "id": t["id"], "name": t["name"], "input": t["args"]} for t in m["tool_calls"]]
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def _native_chat(self, system, messages, tools):
        data = self._post({"model": self.model, "max_tokens": 1024, "system": system,
                           "messages": self._convert(messages),
                           "tools": [{"name": t["name"], "description": t["description"],
                                      "input_schema": t["parameters"]} for t in tools]})
        text = "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")
        calls = [ToolCall(id=b["id"], name=b["name"], args=b.get("input") or {})
                 for b in data["content"] if b["type"] == "tool_use"]
        return LLMResponse(text=text, tool_calls=calls)

    def _plain_chat(self, system, messages, want_json):
        data = self._post({"model": self.model, "max_tokens": 1024, "system": system, "messages": messages})
        return "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")
