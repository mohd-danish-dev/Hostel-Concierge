"""GuestContext: who is logged in. Set by the app, never by the model or the guest's text."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GuestContext:
    guest_id: str
    room: str
    name: str = ""


# Argument names the model is never allowed to supply. They are hidden from tool schemas
# and filled in by code. If the model tries to pass one anyway, the call is blocked.
RESERVED_ARGS = {"guest_id", "room", "room_number", "dry_run"}
