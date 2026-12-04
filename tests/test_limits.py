"""Limits stop a runaway loop with a clear message."""
from agents.concierge import Concierge
from llm.fake import FakeLLM, LoopingLLM


def test_specialist_loop_is_stopped(conn, guest):
    c = Concierge(guest, conn, {"orchestrator": FakeLLM([("ask_kitchen", {"instruction": "Show menu"})]),
                                "kitchen": LoopingLLM(tool="get_menu"), "booking": FakeLLM()})
    t = c.send("what's on the menu?")
    assert t.stopped and "limit" in t.reply.lower()


def test_orchestrator_loop_is_stopped(conn, guest):
    c = Concierge(guest, conn, {"orchestrator": LoopingLLM(tool="ask_kitchen"),
                                "kitchen": FakeLLM(["Menu: coffee"] * 10), "booking": FakeLLM()})
    t = c.send("menu?")
    assert t.stopped and "ask_kitchen" in t.reply


def test_model_call_cap(conn, guest):
    from core.limits import LimitExceeded, RequestLimits
    lim = RequestLimits({"model_calls": {"x": 2}, "tool_calls": {"default": 3}})
    lim.count_model_call("x")
    lim.count_model_call("x")
    try:
        lim.count_model_call("x")
        assert False
    except LimitExceeded as e:
        assert "2 model calls" in e.message
