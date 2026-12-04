"""Run reference prompts R1-R7 as the guest in room 305 and save traces to traces/.

  python app/run_reference_prompts.py              # all, auto-approve
  python app/run_reference_prompts.py --approve ask   # ask you y/n at each approval
  python app/run_reference_prompts.py --only R3 R5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.concierge import Concierge, guest_from_env  # noqa: E402
from core.mcp_client import shared_connection  # noqa: E402
from core.settings import env, trace_dir  # noqa: E402
from core.tracer import Tracer  # noqa: E402
from mcp_server import store  # noqa: E402

PROMPTS = {
    "R1": ["When is my checkout, and which room am I in?"],
    "R2": ["Check me out tomorrow at 7 am."],
    "R3": ["Order a veg sandwich and a coffee to my room."],
    "R4": ["Is the kitchen open now?", "and what's on the menu?"],
    "R5": ["I check out at 7 am tomorrow, can I get breakfast ready?"],
    "R6": ["Show me the booking for room 204."],
    "R7": ["What's the weather today?"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approve", choices=["yes", "no", "ask"], default="yes")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    store.reset()
    guest = guest_from_env()
    conn = shared_connection()
    summary = [f"# Reference prompt traces\n\nGuest: {guest.name}, room {guest.room}. "
               f"Model: {env('LLM_PROVIDER', 'ollama')}/{env('LLM_MODEL', 'phi3')}. Hostel time: {env('HOSTEL_NOW', 'real clock')}\n"]
    for rid, turns in PROMPTS.items():
        if args.only and rid not in args.only:
            continue
        c = Concierge(guest, conn)
        log, tracers = [], []
        for text in turns:
            print(f"\n[{rid}] GUEST: {text}")
            log.append(f"GUEST: {text}")
            t = c.send(text)
            if t.trace and t.trace not in tracers:
                tracers.append(t.trace)
            while t.approval:
                print(f"[{rid}] APPROVAL NEEDED: {t.approval['summary']}")
                ok = args.approve == "yes" or (args.approve == "ask" and input("Approve? [y/n] ").strip().lower().startswith("y"))
                log.append(f"APPROVAL NEEDED: {t.approval['summary']}\nGUEST DECISION: {'APPROVE' if ok else 'REJECT'}")
                t = c.decide(ok)
                if t.trace and t.trace not in tracers:
                    tracers.append(t.trace)
            print(f"[{rid}] CONCIERGE: {t.reply}")
            log.append(f"CONCIERGE: {t.reply}")
            for a in t.actions:
                log.append(f"ACTION: {a['agent']}.{a['tool']} -> {a['status']} ({a['message']})")
        trace = Tracer()
        for tr in tracers:
            trace.events += tr.events
        path = trace.save(rid, header="\n".join(log))
        summary.append(f"## {rid}\n\n```\n" + "\n".join(log) + f"\n```\n\nFull trace: `{Path(path).name}`\n")
    (trace_dir() / "SUMMARY.md").write_text("\n".join(summary))
    print(f"\nSaved traces to {trace_dir()}")


if __name__ == "__main__":
    main()
