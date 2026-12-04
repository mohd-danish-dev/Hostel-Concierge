"""OpenAI and any OpenAI-compatible API (Gemini's OpenAI endpoint, LM Studio, Azure-style proxies)."""
import json

import httpx

from core.settings import env
from llm.base import LLMClient, LLMError, LLMResponse, ToolCall


class OpenAICompatClient(LLMClient):
    provider = "openai"

    def __init__(self, model: str, mode: str = "auto", base_url: str | None = None, api_key: str | None = None):
        super().__init__(model, mode)
        self.base = (base_url or env("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.key = api_key if api_key is not None else env("OPENAI_API_KEY")
        self.timeout = float(env("LLM_TIMEOUT", "120"))

    def _post(self, payload):
        r = httpx.post(f"{self.base}/chat/completions", json=payload, timeout=self.timeout,
                       headers={"Authorization": f"Bearer {self.key}"})
        if r.status_code >= 400:
            raise LLMError(f"{self.provider} error {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]

    @staticmethod
    def _convert(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                calls = []
                for t in m["tool_calls"]:
                    call = {"id": t["id"], "type": "function",
                            "function": {"name": t["name"], "arguments": json.dumps(t["args"])}}
                    if t.get("extra"):  # Gemini: send thought_signature back or it returns 400
                        call["extra_content"] = t["extra"]
                    calls.append(call)
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def _native_chat(self, system, messages, tools):
        payload = {"model": self.model, "messages": self._convert(system, messages), "temperature": 0}
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
        msg = self._post(payload)
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=c.get("id") or ToolCall("x", {}).id, name=c["function"]["name"], args=args,
                                  extra=c.get("extra_content") or None))
        return LLMResponse(text=msg.get("content") or "", tool_calls=calls)

    def _plain_chat(self, system, messages, want_json):
        payload = {"model": self.model, "messages": [{"role": "system", "content": system}] + messages, "temperature": 0}
        if want_json:
            payload["response_format"] = {"type": "json_object"}
        return self._post(payload).get("content") or ""


class GeminiClient(OpenAICompatClient):
    """Gemini through Google's OpenAI-compatible endpoint."""
    provider = "gemini"

    def __init__(self, model: str, mode: str = "auto"):
        super().__init__(model, mode,
                         base_url=env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"),
                         api_key=env("GEMINI_API_KEY"))
