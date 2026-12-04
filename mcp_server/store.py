"""Plain JSON file storage (no database). Atomic writes: temp file + rename."""
import json
import os
import shutil
import tempfile
import threading
from pathlib import Path

from core.settings import data_dir

_LOCK = threading.Lock()
SEED_DIR = Path(__file__).resolve().parent.parent / "data" / "seed"
FILES = ["guests.json", "menu.json", "kitchen_hours.json", "orders.json"]


def _path(name: str) -> Path:
    d = data_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if not p.exists():  # first run: copy from seed
        shutil.copy(SEED_DIR / name, p)
    return p


def load(name: str):
    with _LOCK:
        return json.loads(_path(name).read_text(encoding="utf-8"))


def save(name: str, value) -> None:
    with _LOCK:
        p = _path(name)
        fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2)
        os.replace(tmp, p)


def reset() -> None:
    """Restore live data files from data/seed/."""
    d = data_dir()
    d.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        for name in FILES:
            shutil.copy(SEED_DIR / name, d / name)
