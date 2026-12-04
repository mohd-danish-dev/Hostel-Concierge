"""Gemini (OpenAI-compatible endpoint) needs thought_signature replayed with each tool call."""
from llm.openai_compat import GeminiClient, OpenAICompatClient

SIG = {"google": {"thought_signature": "abc123"}}


def test_signature_captured_and_sent_back(monkeypatch):
    sent = []
    replies = iter([
        {"content": None, "tool_calls": [{"id": "c1", "type": "function", "extra_content": SIG,
                                          "function": {"name": "get_my_booking", "arguments": "{}"}}]},
    ])
    llm = GeminiClient("gemini-2.5-flash", "native")
    monkeypatch.setattr(llm, "_post", lambda payload: (sent.append(payload), next(replies))[1])
    r = llm.chat("sys", [{"role": "user", "content": "my booking?"}], [{"name": "get_my_booking", "description": "d", "parameters": {"type": "object", "properties": {}}}])
    assert r.tool_calls[0].extra == SIG

    history = [{"role": "user", "content": "my booking?"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": "c1", "name": "get_my_booking", "args": {}, "extra": SIG}]},
               {"role": "tool", "tool_call_id": "c1", "name": "get_my_booking", "content": "{}"}]
    msgs = OpenAICompatClient._convert("sys", history)
    assert msgs[2]["tool_calls"][0]["extra_content"] == SIG


def test_no_extra_for_plain_openai():
    msgs = OpenAICompatClient._convert("sys", [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "name": "x", "args": {}}]}])
    assert "extra_content" not in msgs[1]["tool_calls"][0]
