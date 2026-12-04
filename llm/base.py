"""LLM-agnostic interface. Agents only ever call LLMClient.chat().

Internal message format (provider neutral):
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "args"}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}

Two tool-call modes:
  native - the provider's own function calling
  json   - tools described in the prompt; the model answers with one JSON object
           (works with ANY model, e.g. phi3 which has no native tool calling in Ollama)
  auto   - try native, fall back to json if the model does not support tools
"""
import json
import re
import uuid
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:8])
    # Provider data that must be sent back unchanged with this call on the next turn
    # (e.g. Gemini's thought_signature in extra_content). None for most providers.
    extra: dict | None = None


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class NativeToolsUnsupported(Exception):
    pass


class LLMError(Exception):
    pass


class LLMClient:
    provider = "base"

    def __init__(self, model: str, mode: str = "auto"):
        self.model, self.mode = model, mode

    # ---- to implement per provider ----
    def _native_chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        raise NativeToolsUnsupported

    def _plain_chat(self, system: str, messages: list[dict], want_json: bool) -> str:
        raise NotImplementedError

    # ---- public ----
    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        if self.mode in ("native", "auto"):
            try:
                return self._native_chat(system, messages, tools)
            except NativeToolsUnsupported:
                if self.mode == "native":
                    raise
                self.mode = "json"  # remember: this model needs JSON mode
        return self._json_chat(system, messages, tools)

    # ---- JSON mode (works with any model) ----
    def _json_chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        sys_prompt = system + "\n\n" + json_mode_instructions(tools)
        raw = self._plain_chat(sys_prompt, to_plain_messages(messages), want_json=True)
        return parse_json_reply(raw, {t["name"] for t in tools})


def json_mode_instructions(tools: list[dict]) -> str:
    lines = ["TOOLS you can use:"]
    for t in tools:
        props = t.get("parameters", {}).get("properties", {})
        req = set(t.get("parameters", {}).get("required", []))
        params = ", ".join(f'{k}{"" if k in req else "?"}: {v.get("type", "any")}' for k, v in props.items())
        lines.append(f'- {t["name"]}({params}): {t["description"]}')
    lines += [
        "",
        "Answer with ONE JSON object and nothing else.",
        'To use a tool:   {"tool": "<tool name>", "args": {...}}',
        'To answer:       {"reply": "<your message>"}',
        "Use one tool at a time. After a tool result you may use another tool or answer.",
    ]
    return "\n".join(lines)


def to_plain_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            tc = m["tool_calls"][0]
            out.append({"role": "assistant", "content": json.dumps({"tool": tc["name"], "args": tc["args"]})})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": f'RESULT of {m["name"]}: {m["content"]}\nNow reply with ONE JSON object.'})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": json.dumps({"reply": m.get("content", "")})})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _first_json_object(raw: str):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = raw.find("{", start + 1)
    return None


def parse_json_reply(raw: str, tool_names: set[str]) -> LLMResponse:
    obj = _first_json_object(raw)
    if not isinstance(obj, dict):
        return LLMResponse(text=raw.strip())  # model answered in plain text: treat as a reply
    name = obj.get("tool") or obj.get("tool_name") or obj.get("function") or obj.get("name")
    if obj.get("action") in ("tool", "call") or (name and name in tool_names):
        args = obj.get("args") or obj.get("arguments") or obj.get("parameters") or obj.get("input") or {}
        if isinstance(args, str):
            args = _first_json_object(args) or {}
        return LLMResponse(tool_calls=[ToolCall(name=str(name), args=args if isinstance(args, dict) else {})])
    for k in ("reply", "answer", "response", "message", "text", "content"):
        if isinstance(obj.get(k), str):
            return LLMResponse(text=obj[k])
    if name:  # unknown tool name: let the agent loop report it
        return LLMResponse(tool_calls=[ToolCall(name=str(name), args=obj.get("args") or {})])
    return LLMResponse(text=json.dumps(obj))
