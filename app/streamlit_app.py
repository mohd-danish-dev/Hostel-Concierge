"""Sunrise Hostel concierge chat (Streamlit).  Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from agents.concierge import Concierge, guest_from_env  # noqa: E402
from core import clock  # noqa: E402
from core.mcp_client import MCPConnection  # noqa: E402
from core.settings import env  # noqa: E402
from llm.fake import LoopingLLM  # noqa: E402
from mcp_server import store  # noqa: E402

st.set_page_config(page_title="Sunrise Hostel Concierge", page_icon="🏨")


@st.cache_resource
def mcp_connection() -> MCPConnection:
    return MCPConnection()  # one MCP server process, shared by both specialists' toolboxes


def new_concierge(loop_demo: bool = False) -> Concierge:
    llms = {"kitchen": LoopingLLM(tool="get_menu")} if loop_demo else None
    return Concierge(guest_from_env(), mcp_connection(), llms)


ss = st.session_state
if "concierge" not in ss:
    ss.concierge, ss.chat, ss.loop_demo = new_concierge(), [], False
c: Concierge = ss.concierge

# ---------------- sidebar
with st.sidebar:
    st.header("🏨 Sunrise Hostel")
    st.markdown(f"**Logged in:** {c.guest.name}  \n**Room:** {c.guest.room}  \n**Guest id:** `{c.guest.guest_id}`")
    st.caption(f"Hostel time: {clock.now():%a %d %b %Y, %H:%M}" + (" (fixed by HOSTEL_NOW)" if env("HOSTEL_NOW") else ""))
    st.caption(f"Model: {env('LLM_PROVIDER', 'ollama')} / {env('LLM_MODEL', 'phi3')}  ·  tool mode: {env('TOOL_CALL_MODE', 'auto')}")
    if st.button("🧹 New chat"):
        c.reset()
        ss.chat = []
        st.rerun()
    if st.button("♻️ Reset demo data"):
        store.reset()
        st.success("Data files restored from data/seed/.")
    loop = st.toggle("Demo: make Kitchen agent loop", value=ss.loop_demo,
                     help="Replaces the Kitchen model with one that calls get_menu forever, to show limits stopping it.")
    if loop != ss.loop_demo:
        ss.loop_demo, ss.concierge, ss.chat = loop, new_concierge(loop), []
        st.rerun()
    with st.expander("Reference prompts"):
        for p in ["When is my checkout, and which room am I in?", "Check me out tomorrow at 7 am.",
                  "Order a veg sandwich and a coffee to my room.", "Is the kitchen open now?", "and what's on the menu?",
                  "I check out at 7 am tomorrow, can I get breakfast ready?", "Show me the booking for room 204.",
                  "What's the weather today?"]:
            st.code(p, language=None)


def show_turn(turn):
    if turn.reply:
        ss.chat.append({"role": "assistant", "content": turn.reply, "actions": turn.actions,
                        "trace": turn.trace.as_text() if turn.trace else "", "stopped": turn.stopped})


def render_actions(actions):
    icon = {"done": "✅", "rejected": "❌", "refused": "⛔", "error": "⚠️"}
    for a in actions:
        st.caption(f'{icon.get(a["status"], "•")} {a["agent"]}.{a["tool"]}: **{a["status"]}**. {a["message"]}')


# ---------------- chat history
st.title("Concierge")
for m in ss.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("stopped"):
            st.error("Request stopped by a limit.")
        if m.get("actions"):
            render_actions(m["actions"])
        if m.get("trace"):
            with st.expander("Trace"):
                st.code(m["trace"], language=None)

# ---------------- approval card (the whole conversation is paused)
if c.pending:
    a = c.pending["approval"]
    with st.chat_message("assistant", avatar="🛎️"):
        st.warning(f"**Approval needed** ({a['agent']} → `{a['tool']}`)\n\n{a['summary']}")
        col1, col2 = st.columns(2)
        decision = None
        if col1.button("✅ Approve", use_container_width=True):
            decision = True
        if col2.button("❌ Reject", use_container_width=True):
            decision = False
        if decision is not None:
            with st.spinner("Continuing..."):
                show_turn(c.decide(decision))
            st.rerun()

prompt = st.chat_input("Please approve or reject first" if c.pending else "Ask about your booking or the kitchen...",
                       disabled=bool(c.pending))
if prompt:
    ss.chat.append({"role": "user", "content": prompt})
    with st.spinner("Thinking..."):
        turn = c.send(prompt)
    show_turn(turn)
    st.rerun()
