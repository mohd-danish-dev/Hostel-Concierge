"""Every chat request is saved to TRACE_DIR, including the approval decision."""
import json

from core.settings import trace_dir
from tests.test_approval import _confirmed, make


def test_chat_request_trace_saved(conn, guest):
    for f in trace_dir().glob("chat_*"):
        f.unlink()
    c = make(conn, guest,
             orch=[("ask_kitchen", {"instruction": "Order 1 coffee."}), _confirmed],
             kitchen=[("place_order", {"items": [{"item": "Coffee", "qty": 1}]}), "Order placed."])
    c.send("Order a coffee to my room.")
    files = sorted(trace_dir().glob("chat_*.json"))
    assert len(files) == 1                                   # saved while waiting for approval
    c.decide(True)
    assert sorted(trace_dir().glob("chat_*.json")) == files  # same file, updated after the decision
    kinds = [e["kind"] for e in json.loads(files[0].read_text())]
    assert "message" in kinds and "decision" in kinds
    assert "CONCIERGE: Your order was placed." in files[0].with_suffix(".txt").read_text()
