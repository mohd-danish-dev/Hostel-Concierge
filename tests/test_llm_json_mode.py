"""JSON tool-call mode (used for phi3, which has no native tool calling in Ollama)."""
from llm.base import LLMClient, parse_json_reply, to_plain_messages


def test_parse_tool_call_and_reply():
    r = parse_json_reply('{"tool": "get_menu", "args": {}}', {"get_menu"})
    assert r.tool_calls[0].name == "get_menu"
    r = parse_json_reply('Sure! ```json\n{"tool":"ask_kitchen","args":{"instruction":"menu"}}\n```', {"ask_kitchen"})
    assert r.tool_calls[0].args == {"instruction": "menu"}
    assert parse_json_reply('{"reply": "Hi"}', set()).text == "Hi"
    assert parse_json_reply("plain text answer", set()).text == "plain text answer"


def test_fallback_from_native_to_json():
    from llm.base import NativeToolsUnsupported

    class Phi3Like(LLMClient):
        def _native_chat(self, s, m, t):
            raise NativeToolsUnsupported("phi3 does not support tools")

        def _plain_chat(self, s, m, want_json):
            assert "TOOLS you can use" in s and want_json
            return '{"tool": "get_kitchen_status", "args": {}}'

    llm = Phi3Like("phi3", "auto")
    r = llm.chat("sys", [{"role": "user", "content": "open?"}], [{"name": "get_kitchen_status", "description": "d", "parameters": {"type": "object", "properties": {}}}])
    assert r.tool_calls[0].name == "get_kitchen_status" and llm.mode == "json"


def test_plain_messages_conversion():
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "name": "get_menu", "args": {}}]},
            {"role": "tool", "tool_call_id": "1", "name": "get_menu", "content": "{}"}]
    out = to_plain_messages(msgs)
    assert out[1]["role"] == "assistant" and "get_menu" in out[1]["content"]
    assert out[2]["role"] == "user" and out[2]["content"].startswith("RESULT of get_menu")
