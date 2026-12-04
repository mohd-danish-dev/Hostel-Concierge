"""All environment settings come from .env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def data_dir() -> Path:
    p = Path(env("DATA_DIR", str(ROOT / "data")))
    return p if p.is_absolute() else (ROOT / p)


def trace_dir() -> Path:
    p = Path(env("TRACE_DIR", str(ROOT / "traces")))
    return p if p.is_absolute() else (ROOT / p)
