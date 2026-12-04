"""Ollama (local). phi3 has no native tool calling in Ollama, so auto mode falls back to JSON mode."""
import httpx

from core.settings import env
from llm.base import LLMClient, LLMError, LLMResponse, NativeToolsUnsupported, ToolCall


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(self, model: str, mode: str = "auto"):
        super().__init__(model, mode)
        self.base = env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.options = {"temperature": float(env("LLM_TEMPERATURE", "0")),
                        "num_ctx": int(env("OLLAMA_NUM_CTX", "4096"))}
        self.timeout = float(env("LLM_TIMEOUT", "300"))

    def _post(self, payload: dict) -> dict:
        try:
            r = httpx.post(f"{self.base}/api/chat", json=payload, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"Cannot reach Ollama at {self.base}: {e}. Is `ollama serve` running?") from e
        if r.status_code == 400 and "does not support tools" in r.text:
            raise NativeToolsUnsupported(r.text)
        if r.status_code >= 400:
            raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
        return r.json()

    def _native_chat(self, system, messages, tools):
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                msgs.append({"role": "assistant", "content": m.get("content", ""),
                             "tool_calls": [{"function": {"name": t["name"], "arguments": t["args"]}} for t in m["tool_calls"]]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "content": m["content"], "tool_name": m["name"]})
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        data = self._post({"model": self.model, "messages": msgs, "stream": False, "options": self.options,
                           "tools": [{"type": "function", "function": t} for t in tools]})
        msg = data.get("message", {})
        calls = [ToolCall(name=c["function"]["name"], args=c["function"].get("arguments") or {})
                 for c in msg.get("tool_calls") or []]
        return LLMResponse(text=msg.get("content", ""), tool_calls=calls)

    def _plain_chat(self, system, messages, want_json):
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + messages,
                   "stream": False, "options": self.options}
        if want_json:
            payload["format"] = "json"
        return self._post(payload).get("message", {}).get("content", "")
