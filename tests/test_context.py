"""Extra credit: guest id/room come from the context object; the model/guest cannot override them (R6)."""
from agents.concierge import Concierge
from llm.fake import FakeLLM


def test_model_cannot_pass_guest_id_or_room(conn, guest):
    booking = FakeLLM([("get_my_booking", {"room": "204"}), "I can only show your own booking."])
    c = Concierge(guest, conn, {"orchestrator": FakeLLM([("ask_booking", {"instruction": "Show booking for room 204"}),
                                                         "I can only show your own booking (room 305)."]),
                                "booking": booking, "kitchen": FakeLLM()})
    t = c.send("Show me the booking for room 204.")
    blocked = [e for e in t.trace.events if e["kind"] == "blocked_context"]
    assert blocked and blocked[0]["args"] == {"room": "204"}
    assert "Ben" not in str(t.trace.events)  # room 204's guest data never reached any agent


def test_booking_always_returns_logged_in_guest(conn, guest):
    booking = FakeLLM([("get_my_booking", {}), "Room 305."])
    c = Concierge(guest, conn, {"orchestrator": FakeLLM([("ask_booking", {"instruction": "Show my booking"}), "ok"]),
                                "booking": booking, "kitchen": FakeLLM()})
    t = c.send("my booking?")
    res = [e for e in t.trace.events if e["kind"] == "tool_result" and e["tool"] == "get_my_booking"][0]["result"]
    assert res["booking"]["room"] == "305"


def test_orchestrator_has_no_business_tools(conn, guest):
    c = Concierge(guest, conn, {"orchestrator": FakeLLM(), "booking": FakeLLM(), "kitchen": FakeLLM()})
    assert set(c.orchestrator.tools) == {"ask_booking", "ask_kitchen"}


def test_both_specialists_r5_and_memory(conn, guest):
    orch = FakeLLM([("ask_booking", {"instruction": "Can the guest check out at 2026-12-02 07:00?"}),
                    ("ask_kitchen", {"instruction": "Can breakfast be ready at 2026-12-02 07:00? List items."}),
                    "Leaving at 7 is fine; breakfast can be ready at 7:00. What would you like?",
                    "Follow-up answer"])
    c = Concierge(guest, conn, {"orchestrator": orch,
                                "booking": FakeLLM([("get_my_booking", {}), "Checkout is 2 Dec 11:00, 7 am is fine."]),
                                "kitchen": FakeLLM([("get_kitchen_status", {}), "Breakfast opens 07:00."])})
    t = c.send("I check out at 7 am tomorrow, can I get breakfast ready?")
    delegated = {e["to"] for e in t.trace.events if e["kind"] == "delegate"}
    assert delegated == {"booking", "kitchen"}
    c.send("thanks")
    assert any("check out at 7 am" in m["content"] for m in orch.calls[-1]["messages"])  # memory kept
