"""Business rules and error cases, straight on the rules module (no LLM, no MCP)."""
from mcp_server import hostel, store


def test_booking_found_and_not_found():
    assert hostel.get_my_booking("G001")["booking"]["room"] == "305"
    r = hostel.get_my_booking("NOPE")
    assert r["status"] == "error" and r["error"] == "booking_not_found"


def test_checkout_rules():
    assert hostel.request_checkout("G003")["status"] == "refused"          # already checked out
    assert hostel.request_checkout("G004")["status"] == "refused"          # not arrived yet
    assert hostel.request_checkout("G001", "2026-12-09T07:00")["status"] == "refused"  # after booking end
    p = hostel.request_checkout("G001", "tomorrow 07:00", dry_run=True)
    assert p["status"] == "preview" and "02 Dec 07:00" in p["summary"]
    assert store.load("guests.json")[0]["checkout_time"] == "11:00"         # dry run changed nothing


def test_check_in_rules():
    assert hostel.request_check_in("G001")["status"] == "refused"   # already in
    assert hostel.request_check_in("G004")["status"] == "refused"   # arrival is 3 Dec
    assert hostel.request_check_in("G005")["status"] == "ok"        # arrival today


def test_kitchen_open_and_closed(monkeypatch):
    assert hostel.get_kitchen_status()["open_now"] is True
    monkeypatch.setenv("HOSTEL_NOW", "2026-12-01T16:00")
    s = hostel.get_kitchen_status()
    assert s["open_now"] is False and "dinner" in s["next_opening"]
    r = hostel.place_order("G001", [{"item": "Coffee", "qty": 1}])
    assert r["status"] == "refused" and "closed" in r["message"]


def test_out_of_stock_and_unknown_item():
    r = hostel.place_order("G001", [{"item": "Masala Chai", "qty": 1}])
    assert r["status"] == "refused" and "out of stock" in r["message"]
    assert hostel.place_order("G001", [{"item": "Pizza", "qty": 1}])["status"] == "refused"


def test_order_not_checked_in():
    assert hostel.place_order("G004", [{"item": "Coffee"}])["status"] == "refused"


def test_preorder_breakfast_r5():
    assert hostel.place_order("G001", [{"item": "Coffee"}], ready_at="2026-12-02T06:30")["status"] == "refused"  # before 07:00
    r = hostel.place_order("G001", [{"item": "Veg Sandwich"}, {"item": "Coffee"}], ready_at="2026-12-02T07:00")
    assert r["status"] == "ok"
    assert store.load("orders.json")[0]["ready_at"] == "2026-12-02T07:00"
    assert next(m for m in store.load("menu.json") if m["name"] == "Coffee")["stock"] == 24
