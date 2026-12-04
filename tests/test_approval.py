"""Approval is enforced in code: a gated tool inside a specialist pauses the WHOLE conversation."""
from agents.concierge import Concierge
from llm.fake import FakeLLM
from mcp_server import store


def make(conn, guest, orch, kitchen=None, booking=None):
    return Concierge(guest, conn, {"orchestrator": FakeLLM(orch), "kitchen": FakeLLM(kitchen or []),
                                    "booking": FakeLLM(booking or [])})


def _confirmed(messages):
    import json
    last = json.loads(messages[-1]["content"])
    acts = last.get("confirmed_actions", [])
    return "Your order was placed." if acts and acts[-1]["status"] == "done" else "Your order was cancelled, nothing was ordered."


def test_order_pauses_then_approve(conn, guest):
    c = make(conn, guest,
             orch=[("ask_kitchen", {"instruction": "Order 1 veg sandwich and 1 coffee to the room."}), _confirmed],
             kitchen=[("place_order", {"items": [{"item": "Veg Sandwich", "qty": 1}, {"item": "Coffee", "qty": 1}]}),
                      "Order placed."])
    t = c.send("Order a veg sandwich and a coffee to my room.")
    assert t.approval and t.reply is None
    assert "Veg Sandwich" in t.approval["summary"] and "room 305" in t.approval["summary"]
    assert store.load("orders.json") == []                     # nothing happened before approval
    assert c.send("hello?").approval                           # whole conversation is paused
    t2 = c.decide(True)
    assert t2.reply == "Your order was placed."
    assert len(store.load("orders.json")) == 1
    assert t2.actions[-1]["status"] == "done"


def test_order_reject_changes_nothing(conn, guest):
    c = make(conn, guest,
             orch=[("ask_kitchen", {"instruction": "Order 1 coffee."}), _confirmed],
             kitchen=[("place_order", {"items": [{"item": "Coffee", "qty": 1}]}), "The guest rejected the order."])
    assert c.send("coffee please").approval
    t = c.decide(False)
    assert store.load("orders.json") == []
    assert t.actions[-1]["status"] == "rejected"
    assert "cancelled" in t.reply


def test_out_of_stock_never_asks_for_approval(conn, guest):
    c = make(conn, guest,
             orch=[("ask_kitchen", {"instruction": "Order 1 masala chai."}), "Sorry, masala chai is out of stock."],
             kitchen=[("place_order", {"items": [{"item": "Masala Chai", "qty": 1}]}), "Masala chai is out of stock."])
    t = c.send("masala chai please")
    assert t.approval is None and "out of stock" in t.reply
    assert t.actions[-1]["status"] == "refused"


def test_checkout_approval_r2(conn, guest):
    c = make(conn, guest,
             orch=[("ask_booking", {"instruction": "Check the guest out on 2026-12-02 at 07:00."}), "Done."],
             booking=[("request_checkout", {"when": "2026-12-02T07:00"}), "Checkout scheduled."])
    t = c.send("Check me out tomorrow at 7 am.")
    assert t.approval and "07:00" in t.approval["summary"]
    assert store.load("guests.json")[0]["checkout_time"] == "11:00"
    c.decide(True)
    assert store.load("guests.json")[0]["checkout_time"] == "07:00"
