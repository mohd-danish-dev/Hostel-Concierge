"""Injectable clock. HOSTEL_NOW=2026-12-01T08:30 freezes time for demos/tests."""
from datetime import datetime

from core.settings import env


def now() -> datetime:
    fixed = env("HOSTEL_NOW")
    if fixed:
        return datetime.fromisoformat(fixed)
    return datetime.now().replace(second=0, microsecond=0)
