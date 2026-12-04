"""MCP server: serves the 6 hostel tools over stdio.

Run directly:  python -m mcp_server.server
The parameters guest_id and dry_run are filled in by our client code (core/mcp_client.py)
from the GuestContext and the approval gate. The model never sees or sets them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from mcp_server import hostel  # noqa: E402

mcp = FastMCP("sunrise-hostel")


# ---- Booking tools ----
@mcp.tool()
def get_my_booking(guest_id: str) -> dict:
    """Get the logged-in guest's own booking: room, check-in date, checkout date/time and status."""
    return hostel.get_my_booking(guest_id)


@mcp.tool()
def request_check_in(guest_id: str, dry_run: bool = False) -> dict:
    """Check the logged-in guest in. Only allowed when status is 'booked' and the arrival date has come. Needs guest approval."""
    return hostel.request_check_in(guest_id, dry_run)


@mcp.tool()
def request_checkout(guest_id: str, when: str | None = None, dry_run: bool = False) -> dict:
    """Check the logged-in guest out now, or schedule checkout at `when` (e.g. '2026-12-02T07:00' or 'tomorrow 07:00'). Only for checked-in guests. Needs guest approval."""
    return hostel.request_checkout(guest_id, when, dry_run)


# ---- Kitchen tools ----
@mcp.tool()
def get_menu() -> dict:
    """List menu items with price, allergens and stock (stock 0 = unavailable)."""
    return hostel.get_menu()


@mcp.tool()
def get_kitchen_status() -> dict:
    """Is the kitchen open right now? Also returns meal hours and next opening."""
    return hostel.get_kitchen_status()


@mcp.tool()
def place_order(guest_id: str, items: list[dict], ready_at: str | None = None, dry_run: bool = False) -> dict:
    """Order food to the guest's room. items = [{"item": "<name or item_id>", "qty": 1}].
    ready_at is optional, for a pre-order (e.g. 'tomorrow 07:00'); leave it empty to order now. Needs guest approval."""
    return hostel.place_order(guest_id, items, ready_at, dry_run)


if __name__ == "__main__":
    mcp.run()  # stdio
