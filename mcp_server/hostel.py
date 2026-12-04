"""Business rules for Sunrise Hostel. Pure Python, independent of any LLM.

Every function takes guest_id from the app's GuestContext (never from the model).
Gated actions support dry_run=True: validate and return a preview without changing data.
Results always have a "status": ok | preview | refused | error.
"""
from datetime import datetime, time, timedelta

from core import clock
from mcp_server import store


# ---------- helpers ----------
def _find_guest(guest_id: str):
    for g in store.load("guests.json"):
        if g["guest_id"] == guest_id:
            return g
    return None


def _checkout_dt(g) -> datetime:
    return datetime.fromisoformat(f'{g["checkout_date"]}T{g["checkout_time"]}')


def _parse_time(value: str | None, now: datetime) -> datetime | None:
    """Accept '2026-12-02T07:00', '2026-12-02 07:00', '07:00', 'tomorrow 07:00', 'today 19:30'."""
    if not value:
        return None
    v = str(value).strip().lower().replace("  ", " ")
    day = now.date()
    if v.startswith("tomorrow"):
        day, v = day + timedelta(days=1), v[len("tomorrow"):].strip()
    elif v.startswith("today"):
        v = v[len("today"):].strip()
    try:
        return datetime.fromisoformat(v.replace(" ", "T"))
    except ValueError:
        pass
    for fmt in ("%H:%M", "%I:%M %p", "%I %p", "%I%p", "%I:%M%p"):
        try:
            t = datetime.strptime(v.upper(), fmt).time()
            return datetime.combine(day, t)
        except ValueError:
            continue
    raise ValueError(f"Could not understand the time '{value}'. Use a format like '2026-12-02T07:00'.")


def _meals():
    return store.load("kitchen_hours.json")["meals"]


def _meal_at(dt: datetime):
    for m in _meals():
        if time.fromisoformat(m["open"]) <= dt.time() < time.fromisoformat(m["close"]):
            return m
    return None


def _next_opening(dt: datetime):
    for day_offset in (0, 1):
        day = dt.date() + timedelta(days=day_offset)
        for m in _meals():
            start = datetime.combine(day, time.fromisoformat(m["open"]))
            if start > dt:
                return m["meal"], start
    return None, None


def _booking_view(g):
    return {
        "name": g["name"], "room": g["room"], "status": g["status"],
        "check_in_date": g["check_in_date"], "checkout_date": g["checkout_date"],
        "checkout_time": g["checkout_time"],
    }


def _not_found():
    return {"status": "error", "error": "booking_not_found",
            "message": "No booking was found for this guest. Please contact the front desk."}


# ---------- Booking tools ----------
def get_my_booking(guest_id: str) -> dict:
    g = _find_guest(guest_id)
    if not g:
        return _not_found()
    return {"status": "ok", "booking": _booking_view(g), "now": clock.now().isoformat(timespec="minutes")}


def request_check_in(guest_id: str, dry_run: bool = False) -> dict:
    g = _find_guest(guest_id)
    if not g:
        return _not_found()
    now = clock.now()
    if g["status"] == "checked-in":
        return {"status": "refused", "message": f'You are already checked in to room {g["room"]}.'}
    if g["status"] == "checked-out":
        return {"status": "refused", "message": "This booking is already checked out, so check-in is not possible."}
    if now.date() < datetime.fromisoformat(g["check_in_date"]).date():
        return {"status": "refused", "message": f'Check-in opens on your arrival date {g["check_in_date"]}, not before.'}
    if now > _checkout_dt(g):
        return {"status": "refused", "message": "This booking's dates have already ended."}
    summary = f'Check in {g["name"]} to room {g["room"]} now ({now:%d %b %H:%M}).'
    if dry_run:
        return {"status": "preview", "action": "check_in", "summary": summary}
    guests = store.load("guests.json")
    for row in guests:
        if row["guest_id"] == guest_id:
            row["status"] = "checked-in"
    store.save("guests.json", guests)
    return {"status": "ok", "action": "check_in", "message": f'Checked in to room {g["room"]}.'}


def request_checkout(guest_id: str, when: str | None = None, dry_run: bool = False) -> dict:
    g = _find_guest(guest_id)
    if not g:
        return _not_found()
    now = clock.now()
    if g["status"] == "booked":
        return {"status": "refused", "message": "You have not checked in yet, so checkout is not possible."}
    if g["status"] == "checked-out":
        return {"status": "refused", "message": "You are already checked out."}
    try:
        at = _parse_time(when, now) or now
    except ValueError as e:
        return {"status": "error", "error": "bad_time", "message": str(e)}
    if at < now - timedelta(minutes=1):
        return {"status": "refused", "message": f"{at:%d %b %H:%M} is in the past."}
    if at > _checkout_dt(g):
        return {"status": "refused",
                "message": f'Your booking ends {g["checkout_date"]} at {g["checkout_time"]}. '
                           f"Checkout at {at:%d %b %H:%M} is after that; extending a stay needs the front desk."}
    immediate = at <= now + timedelta(minutes=1)
    summary = (f'Check out of room {g["room"]} now ({at:%d %b %H:%M}).' if immediate
               else f'Schedule checkout of room {g["room"]} for {at:%d %b %H:%M} (booking ends {g["checkout_date"]} {g["checkout_time"]}).')
    if dry_run:
        return {"status": "preview", "action": "checkout", "summary": summary}
    guests = store.load("guests.json")
    for row in guests:
        if row["guest_id"] == guest_id:
            row["checkout_date"], row["checkout_time"] = at.date().isoformat(), at.strftime("%H:%M")
            if immediate:
                row["status"] = "checked-out"
    store.save("guests.json", guests)
    msg = (f'Checked out of room {g["room"]}.' if immediate
           else f'Checkout scheduled for {at:%d %b %H:%M}.')
    return {"status": "ok", "action": "checkout", "message": msg}


# ---------- Kitchen tools ----------
def get_menu() -> dict:
    items = [{"item_id": m["item_id"], "name": m["name"], "price": m["price"],
              "allergens": m["allergens"], "stock": m["stock"],
              "available": m["stock"] > 0} for m in store.load("menu.json")]
    return {"status": "ok", "currency": "INR", "items": items}


def get_kitchen_status() -> dict:
    now = clock.now()
    meal = _meal_at(now)
    hours = {m["meal"]: f'{m["open"]}-{m["close"]}' for m in _meals()}
    if meal:
        return {"status": "ok", "open_now": True, "current_meal": meal["meal"],
                "closes_at": meal["close"], "now": now.strftime("%H:%M"), "hours": hours}
    nm, nt = _next_opening(now)
    return {"status": "ok", "open_now": False, "now": now.strftime("%H:%M"),
            "next_opening": f"{nm} at {nt:%H:%M} on {nt:%d %b}" if nm else None, "hours": hours}


def _match_item(menu, key: str):
    k = str(key).strip().lower()
    for m in menu:
        if m["item_id"].lower() == k or m["name"].lower() == k:
            return m
    for m in menu:  # loose match: "veg sandwich" vs "Veg Sandwich", "sandwich"
        if k in m["name"].lower() or m["name"].lower() in k:
            return m
    return None


def place_order(guest_id: str, items: list, ready_at: str | None = None, dry_run: bool = False) -> dict:
    g = _find_guest(guest_id)
    if not g:
        return _not_found()
    if g["status"] != "checked-in":
        return {"status": "refused",
                "message": f'Orders are only for checked-in guests (your status is {g["status"]}).'}
    if not items:
        return {"status": "error", "error": "no_items", "message": "No items given. Ask the guest what to order."}
    now = clock.now()
    menu = store.load("menu.json")
    lines, problems = [], []
    for it in items:
        if isinstance(it, str):
            it = {"item": it, "qty": 1}
        key = it.get("item_id") or it.get("item") or it.get("name") or ""
        qty = int(it.get("qty") or it.get("quantity") or 1)
        m = _match_item(menu, key)
        if not m:
            problems.append(f"'{key}' is not on the menu")
        elif m["stock"] < qty:
            problems.append(f'{m["name"]} is out of stock' if m["stock"] == 0 else f'only {m["stock"]} {m["name"]} left')
        else:
            lines.append({"item_id": m["item_id"], "name": m["name"], "qty": qty,
                          "price": m["price"], "allergens": m["allergens"]})
    if problems:
        return {"status": "refused", "message": "Cannot place this order: " + "; ".join(problems) + "."}

    # timing
    try:
        at = _parse_time(ready_at, now)
    except ValueError as e:
        return {"status": "error", "error": "bad_time", "message": str(e)}
    if at is None:
        if not _meal_at(now):
            nm, nt = _next_opening(now)
            return {"status": "refused", "message": f"The kitchen is closed now. It opens next for {nm} at {nt:%H:%M} on {nt:%d %b}."}
        when_txt = "as soon as possible"
    else:
        if at < now:
            return {"status": "refused", "message": f"{at:%d %b %H:%M} is in the past."}
        if at > now + timedelta(days=1, hours=12):
            return {"status": "refused", "message": "Pre-orders can only be placed for today or tomorrow."}
        if at > _checkout_dt(g):
            return {"status": "refused",
                    "message": f'{at:%H:%M} is after your checkout ({g["checkout_date"]} {g["checkout_time"]}).'}
        if not _meal_at(at):
            nm, nt = _next_opening(at)
            return {"status": "refused",
                    "message": f"The kitchen is closed at {at:%H:%M}. Earliest possible is {nm} at {nt:%H:%M} on {nt:%d %b}."}
        when_txt = f"ready at {at:%d %b %H:%M}"

    total = sum(l["qty"] * l["price"] for l in lines)
    warn = sorted({a for l in lines for a in l["allergens"]})
    summary = (f'Order for room {g["room"]}, {when_txt}: '
               + ", ".join(f'{l["qty"]} x {l["name"]} (Rs {l["price"]})' for l in lines)
               + f". Total Rs {total}." + (f' Allergens: {", ".join(warn)}.' if warn else ""))
    if dry_run:
        return {"status": "preview", "action": "order", "summary": summary}

    for l in lines:
        for m in menu:
            if m["item_id"] == l["item_id"]:
                m["stock"] -= l["qty"]
    store.save("menu.json", menu)
    orders = store.load("orders.json")
    order_id = f"ORD-{1001 + len(orders)}"
    orders.append({"order_id": order_id, "guest_id": guest_id, "room": g["room"],
                   "items": [{k: l[k] for k in ("item_id", "name", "qty", "price")} for l in lines],
                   "total": total, "ready_at": at.isoformat(timespec="minutes") if at else None,
                   "placed_at": now.isoformat(timespec="minutes"), "status": "placed"})
    store.save("orders.json", orders)
    return {"status": "ok", "action": "order", "order_id": order_id, "message": f"Order {order_id} placed. {summary}"}
