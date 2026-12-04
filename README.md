# Sunrise Hostel Concierge 

A multi-agent concierge for a fictional hostel. An **orchestrator** talks to the logged-in guest and delegates to two
**specialists** (Booking, Kitchen). Specialists load their tools from an **MCP server**. Risky actions pause for
**guest approval**, and all safety rules are enforced **in code**. Plain Python, our own agent loop, **LLM-agnostic**
(Ollama/phi3 by default; OpenAI, Gemini, Claude by changing `.env`).

## Demo

[![Hostel Concierge demo video](https://img.youtube.com/vi/M0zSZG6Io2A/maxresdefault.jpg)](https://youtu.be/M0zSZG6Io2A)

Click the image to watch the 3-4 minute demo on YouTube: R3 with an approval, R5 using both specialists, and a limit stopping a loop.

## Quick start (macOS)

```bash
cd Hostel_Concierge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # already set for Ollama + phi3
ollama serve &                  # if Ollama is not already running
ollama pull phi3

python -m pytest -q             # 26 tests, no LLM needed (fake LLM)
python -m streamlit run app/streamlit_app.py
python app/run_reference_prompts.py          # R1-R7 -> traces/ (auto-approve)
python app/run_reference_prompts.py --approve ask
```

> Always use `python -m streamlit` / `python -m pytest` inside the activated `.venv`. A plain `streamlit` or `pytest`
> may be a global install that does not have the `mcp` package (error: `No module named 'mcp'`).

Logged-in guest: **Aisha Khan, room 305** (`GUEST_ID=G001`). Hostel clock is frozen at **1 Dec 2026 08:30**
(`HOSTEL_NOW`) so the kitchen is open for breakfast and "tomorrow" = 2 Dec. Empty `HOSTEL_NOW` = real clock.
Sidebar button **Reset demo data** restores `data/*.json` from `data/seed/`.

## Architecture

```mermaid
flowchart TD
    G["Guest (Streamlit UI)<br/>logged in: room 305"] -->|message| O
    CTX[["GuestContext<br/>guest_id, room<br/>set by app, never by model"]] -.->|injected| O

    subgraph GUARDS["Code guards (core/agent_loop.py)"]
        O["Orchestrator agent<br/>chat history, NO business tools"]
        O -->|"ask_booking(instruction)"| B["Booking specialist<br/>MCP client"]
        O -->|"ask_kitchen(instruction)"| K["Kitchen specialist<br/>MCP client"]
    end

    B -->|"allow-list: booking tools only"| S
    K -->|"allow-list: kitchen tools only"| S

    subgraph S["MCP server (stdio, FastMCP)"]
        T1["get_my_booking"]
        T2["request_check_in *"]
        T3["request_checkout *"]
        T4["get_menu"]
        T5["get_kitchen_status"]
        T6["place_order *"]
    end

    S --> D[("data/*.json<br/>guests, menu,<br/>kitchen_hours, orders")]
    CFG[/"config/*.yaml<br/>allowlist, approvals, limits"/] -.-> GUARDS
    ENV[/".env<br/>LLM provider + model"/] -.-> LLM["LLM adapters<br/>Ollama phi3 / OpenAI / Gemini / Claude"]
    LLM -.-> O
    LLM -.-> B
    LLM -.-> K
```
`*` = needs guest approval (from `config/approvals.yaml`).

### Approval flow (R3)

```mermaid
sequenceDiagram
    actor Guest
    participant UI as Streamlit
    participant O as Orchestrator
    participant K as Kitchen specialist
    participant M as MCP server

    Guest->>UI: Order a veg sandwich and a coffee
    UI->>O: send()
    O->>K: ask_kitchen("Order 1 veg sandwich + 1 coffee")
    K->>M: place_order(dry_run=true, guest_id from context)
    M-->>K: preview (items, total, allergens)
    K--xO: Paused (approval needed)
    O--xUI: Paused, whole chat stops
    UI->>Guest: Approve / Reject card
    Guest->>UI: Approve
    UI->>O: decide(true) resumes
    O->>K: resume at same tool call
    K->>M: place_order(dry_run=false)
    M-->>K: ok, ORD-1001
    K-->>O: reply + confirmed_actions
    O-->>UI: "Your order ORD-1001 is placed"
```

| Requirement | Where |
|---|---|
| MCP server, 6 tools (read + gated per specialist) | `mcp_server/server.py`, rules in `mcp_server/hostel.py` |
| Specialists are MCP clients | `core/mcp_client.py` (`SpecialistToolbox`) |
| Specialists as tools of the orchestrator | `core/agent_loop.py` (`SpecialistTool`), wired in `agents/concierge.py` |
| Limits per agent and per tool | `config/limits.yaml`, `core/limits.py`, counted in `Agent._loop` / `_execute` |
| Tool allow-lists in code + test | `config/allowlist.yaml`, `SpecialistToolbox`, `Agent.__init__`/`_execute`, `tests/test_allowlist.py` |
| Human approval in code, pauses whole chat | `config/approvals.yaml`, `Agent._execute` raises `Paused`, bubbles up, `Concierge.decide()` resumes |
| Short-term memory | `Concierge.history` (orchestrator only) |
| Extra credit: context object | `core/context.py` `GuestContext`; schemas hide `guest_id`; code injects it; `tests/test_context.py` |
| LLM-agnostic | `llm/` adapters + JSON tool mode for models without tool calling (phi3) |

## How approval works
1. A specialist's model asks for a gated tool (e.g. `place_order`).
2. Code runs it with `dry_run=True`. If the server refuses (closed, out of stock, wrong status) the refusal goes back
   to the model, no approval asked.
3. Otherwise the loop raises `Paused` with a summary. The orchestrator's loop wraps its own state around it, so the
   whole conversation stops. The UI shows **Approve / Reject**; chat input is disabled.
4. `Concierge.decide()` resumes the orchestrator, which resumes the specialist at the exact tool call.
   Approve → real call. Reject → tool result "REJECTED, NOT done". Every outcome is logged in `actions`
   (shown under each reply), so the UI shows the truth even if a model words it badly.

## Limits demo (for the video)
Sidebar toggle **"Demo: make Kitchen agent loop"** swaps the Kitchen model for one that calls `get_menu` forever.
Ask "what's on the menu?" → stopped with "the tool 'get_menu' (used by kitchen) reached its limit of 3 runs".
Or set `KITCHEN_PROVIDER=loop` in `.env`.

## Switching models (.env)
```
LLM_PROVIDER=ollama   LLM_MODEL=phi3              # default
LLM_PROVIDER=ollama   LLM_MODEL=qwen2.5:7b        # better tool use, native tools
LLM_PROVIDER=openai   LLM_MODEL=gpt-4o-mini   OPENAI_API_KEY=...
LLM_PROVIDER=gemini   LLM_MODEL=gemini-2.0-flash  GEMINI_API_KEY=...
LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-4-5 ANTHROPIC_API_KEY=...
ORCHESTRATOR_MODEL=...   # per-agent override
```
phi3 has no native tool calling in Ollama, so `TOOL_CALL_MODE=auto` falls back to **JSON mode**: tools are described in
the prompt and the model answers with one JSON object, which our code parses and validates.

## Mock data (`data/seed/`)
- `guests.json`: 5 guests. G001 room 305 checked-in (demo), G002 room 204 (R6 target), G003 checked-out, G004 not yet arrived, G005 arrives today.
- `menu.json`: 8 items. Masala Chai stock 0, Peanut Butter Toast contains peanuts.
- `kitchen_hours.json`: breakfast 07:00-10:30, lunch 12:00-15:00, dinner 19:00-22:30.
- `orders.json`: approved orders are appended here.

## Reference prompts
See `app/run_reference_prompts.py` (R1-R7). Output goes to `traces/R*.txt|json` and `traces/SUMMARY.md`.
Every chat request in the Streamlit app is also saved to `traces/chat_<time>.txt|json` (turn off with `SAVE_TRACES=false` in `.env`).
