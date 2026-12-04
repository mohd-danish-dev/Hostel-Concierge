"""Simple event trace for each request. Shown in the UI and saved to traces/."""
import json
from datetime import datetime

from core.settings import trace_dir


class Tracer:
    def __init__(self):
        self.events: list[dict] = []

    def log(self, agent: str, kind: str, **data) -> None:
        self.events.append({"t": datetime.now().strftime("%H:%M:%S"), "agent": agent, "kind": kind, **data})

    def as_text(self) -> str:
        out = []
        for e in self.events:
            extra = {k: v for k, v in e.items() if k not in ("t", "agent", "kind")}
            out.append(f'[{e["t"]}] {e["agent"]:<12} {e["kind"]:<16} {json.dumps(extra, ensure_ascii=False)[:600]}')
        return "\n".join(out)

    def save(self, name: str, header: str = "") -> str:
        d = trace_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(self.events, indent=2, ensure_ascii=False))
        (d / f"{name}.txt").write_text((header + "\n\n" if header else "") + self.as_text())
        return str(d / f"{name}.txt")
