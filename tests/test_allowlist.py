"""Required test: Kitchen cannot get a Booking tool, and Booking cannot get a Kitchen tool."""
import pytest

from core.agent_loop import Agent, RunContext, mcp_tools_for
from core.mcp_client import SpecialistToolbox, ToolNotAllowed
from llm.fake import FakeLLM

BOOKING = {"get_my_booking", "request_check_in", "request_checkout"}
KITCHEN = {"get_menu", "get_kitchen_status", "place_order"}


def test_kitchen_only_gets_kitchen_tools(conn, guest):
    box = SpecialistToolbox("kitchen", conn, guest)
    names = {t["name"] for t in box.tool_specs()}
    assert names == KITCHEN and not names & BOOKING
    with pytest.raises(ToolNotAllowed):
        box.call("get_my_booking", {})


def test_booking_only_gets_booking_tools(conn, guest):
    box = SpecialistToolbox("booking", conn, guest)
    names = {t["name"] for t in box.tool_specs()}
    assert names == BOOKING and not names & KITCHEN
    with pytest.raises(ToolNotAllowed):
        box.call("place_order", {"items": [{"item": "Coffee"}]})


def test_kitchen_agent_cannot_call_booking_tool_even_if_model_asks(conn, guest):
    llm = FakeLLM([("request_checkout", {}), "ok"])
    kitchen = Agent("kitchen", "k", llm, mcp_tools_for("kitchen", SpecialistToolbox("kitchen", conn, guest)))
    rc = RunContext(guest=guest)
    kitchen.run([{"role": "user", "content": "check me out"}], rc)
    assert any(e["kind"] == "blocked_tool" and e["tool"] == "request_checkout" for e in rc.tracer.events)
    assert "request_checkout" not in llm.calls[0]["tools"]


def test_cannot_build_agent_with_foreign_tool(conn, guest):
    booking_tools = mcp_tools_for("booking", SpecialistToolbox("booking", conn, guest))
    with pytest.raises(PermissionError):
        Agent("kitchen", "k", FakeLLM(), booking_tools)


def test_schemas_hide_guest_id(conn, guest):
    for agent in ("booking", "kitchen"):
        for spec in SpecialistToolbox(agent, conn, guest).tool_specs():
            assert "guest_id" not in spec["parameters"].get("properties", {})
            assert "dry_run" not in spec["parameters"].get("properties", {})
