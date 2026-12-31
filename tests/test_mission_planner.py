import asyncio
import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from src.agents.mission_planner import (
    DEFAULT_TAKEOFF_ALTITUDE_M,
    FlightPlan,
    PlannedWaypoint,
    _deduplicate_waypoints,
    _parse_plan_from_response,
    run_mission,
)
from src.mcp_server import drone_tools


class _ScriptedChatModel(BaseChatModel):
    """Minimal deterministic chat model for testing Plan -> Validate -> Execute."""

    responses: list[AIMessage]
    seen_tool_messages: list[dict[str, Any]] = Field(default_factory=list)
    _idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-fake-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        for msg in messages:
            if isinstance(msg, ToolMessage) and isinstance(msg.content, str):
                try:
                    parsed = json.loads(msg.content)
                    if isinstance(parsed, dict):
                        self.seen_tool_messages.append(parsed)
                except json.JSONDecodeError:
                    pass

        idx = min(self._idx, len(self.responses) - 1)
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


def _plan_call(
    call_id: str,
    *,
    takeoff_altitude_m: float = 6.0,
    waypoints: list[dict[str, Any]],
    return_altitude_m: float = 6.0,
    reasoning: str = "test plan",
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "name": "submit_flight_plan",
                "args": {
                    "takeoff_altitude_m": takeoff_altitude_m,
                    "waypoints": waypoints,
                    "return_altitude_m": return_altitude_m,
                    "reasoning": reasoning,
                },
                "type": "tool_call",
            }
        ],
    )


def test_plan_validate_execute_step_by_step_nominal():
    model = _ScriptedChatModel(
        responses=[
            _plan_call(
                "plan_1",
                takeoff_altitude_m=6.0,
                waypoints=[
                    {"x": 10.0, "y": 0.0, "altitude_m": 6.0, "purpose": "east_leg"},
                    {"x": 10.0, "y": -5.0, "altitude_m": 6.0, "purpose": "south_leg"},
                ],
                return_altitude_m=6.0,
            )
        ]
    )

    final_state = asyncio.run(
        run_mission(
            goal="Take off to 6m, visit (10, 0) and (10, -5), then return safely.",
            sim_mode="mock",
            max_replans=3,
            model=model,
        )
    )

    assert final_state["status"] == "completed"
    assert final_state["plan_approved"] is True
    assert final_state["replan_count"] == 0

    executed = final_state["executed_results"]
    assert [e["step"]["type"] for e in executed] == [
        "takeoff",
        "goto_waypoint",
        "goto_waypoint",
        "return_to_base",
    ]
    assert all(e["result"]["status"] == "completed" for e in executed)

    tel = final_state["telemetry"]
    assert (tel["x"], tel["y"], tel["altitude_m"]) == (0.0, 0.0, 0.0)
    assert tel["is_armed"] is False


def test_preflight_validation_rejects_nfz_before_takeoff_then_replans():
    model = _ScriptedChatModel(
        responses=[
            # Attempt 1: straight across NFZ (0, 18) -> rejected BEFORE takeoff!
            _plan_call(
                "plan_bad",
                takeoff_altitude_m=6.0,
                waypoints=[{"x": 0.0, "y": 30.0, "altitude_m": 6.0, "purpose": "direct"}],
                return_altitude_m=6.0,
            ),
            # Attempt 2: detour East around NFZ and back via East side
            _plan_call(
                "plan_good",
                takeoff_altitude_m=6.0,
                waypoints=[
                    {"x": 10.0, "y": 18.0, "altitude_m": 6.0, "purpose": "east_detour"},
                    {"x": 0.0, "y": 30.0, "altitude_m": 6.0, "purpose": "target"},
                    {"x": 10.0, "y": 18.0, "altitude_m": 6.0, "purpose": "east_return"},
                ],
                return_altitude_m=6.0,
            ),
        ]
    )

    final_state = asyncio.run(
        run_mission(
            goal="Fly to (0, 30) at 6m avoiding the No-Fly Zone, then return home.",
            sim_mode="mock",
            max_replans=3,
            model=model,
        )
    )

    assert final_state["status"] == "completed"
    assert final_state["replan_count"] == 1
    assert any(
        m.get("approved") is False and m.get("reason_code") == "NO_FLY_ZONE_VIOLATION"
        for m in model.seen_tool_messages
    )
    assert [e["step"]["type"] for e in final_state["executed_results"]] == [
        "takeoff",
        "goto_waypoint",
        "goto_waypoint",
        "goto_waypoint",
        "return_to_base",
    ]


def test_exhausted_replans_aborts_before_arming():
    model = _ScriptedChatModel(
        responses=[
            _plan_call(
                f"plan_bad_{i}",
                waypoints=[{"x": 5.0, "y": 0.0, "altitude_m": 30.0}],  # Above max_alt=25.0
            )
            for i in range(5)
        ]
    )

    final_state = asyncio.run(
        run_mission(
            goal="Fly to (5, 0) at 30m",
            sim_mode="mock",
            max_replans=2,
            model=model,
        )
    )

    assert final_state["status"] == "aborted"
    assert final_state["replan_count"] == 2
    assert final_state["executed_results"] == []
    assert final_state["telemetry"]["is_armed"] is False


def test_fixed_takeoff_altitude_ignores_llm_takeoff_override():
    model = _ScriptedChatModel(
        responses=[
            _plan_call(
                "plan_bad_takeoff",
                takeoff_altitude_m=0.118,  # Copied telemetry altitude -> must be ignored
                waypoints=[
                    {"x": 5.0, "y": 5.0, "altitude_m": 9.0, "purpose": "target_1"},
                    {"x": -5.0, "y": 5.0, "altitude_m": 12.0, "purpose": "target_2"},
                ],
                return_altitude_m=6.0,
            )
        ]
    )

    final_state = asyncio.run(
        run_mission(
            goal="Fly to (5, 5) at 9m, then (-5, 5) at 12m, then return.",
            sim_mode="mock",
            max_replans=2,
            model=model,
        )
    )

    assert final_state["status"] == "completed"
    executed = final_state["executed_results"]
    assert executed[0]["step"] == {
        "type": "takeoff",
        "altitude_m": DEFAULT_TAKEOFF_ALTITUDE_M,
    }
    assert [e["step"]["type"] for e in executed] == [
        "takeoff",
        "goto_waypoint",
        "goto_waypoint",
        "return_to_base",
    ]
    assert "takeoff_altitude_m" not in FlightPlan.model_fields


def test_parse_plan_raw_decode_ignores_trailing_text_and_extra_braces():
    noisy = (
        "Here is the plan:\n"
        '{"reasoning": "ok", '
        '"waypoints": [{"x": 10.0, "y": 0.0, "altitude_m": 6.0, "purpose": "target"}], '
        '"return_altitude_m": 6.0}\n'
        "}} extra text after json"
    )
    plan, tool_call_id, err = _parse_plan_from_response(AIMessage(content=noisy))
    assert err is None
    assert tool_call_id is None
    assert plan is not None
    assert len(plan.waypoints) == 1
    assert (plan.waypoints[0].x, plan.waypoints[0].y, plan.waypoints[0].altitude_m) == (
        10.0,
        0.0,
        6.0,
    )


def test_parse_plan_raw_decode_unwraps_tool_envelope():
    wrapped = (
        '{"name": "submit_flight_plan", "arguments": {'
        '"reasoning": "safe", '
        '"waypoints": [{"x": 8.0, "y": 2.0, "altitude_m": 6.0}], '
        '"return_altitude_m": 6.0}} trailing note'
    )
    plan, tool_call_id, err = _parse_plan_from_response(AIMessage(content=wrapped))
    assert err is None
    assert tool_call_id is None
    assert plan is not None
    assert len(plan.waypoints) == 1
    assert (plan.waypoints[0].x, plan.waypoints[0].y) == (8.0, 2.0)


def test_deduplicate_waypoints_strips_home_and_consecutive_duplicates():
    plan = FlightPlan(
        return_altitude_m=6.0,
        waypoints=[
            PlannedWaypoint(x=0.0, y=0.0, altitude_m=5.0, purpose="redundant_takeoff"),
            PlannedWaypoint(x=10.0, y=0.0, altitude_m=6.0, purpose="target"),
            PlannedWaypoint(x=10.0, y=0.0, altitude_m=6.0, purpose="duplicate_target"),
            PlannedWaypoint(x=0.0, y=0.0, altitude_m=6.0, purpose="redundant_return"),
        ],
    )
    cleaned, removed = _deduplicate_waypoints(
        plan, {"is_armed": False, "x": 0.0, "y": 0.0, "altitude_m": 0.0}
    )
    assert len(removed) == 3
    assert [(w.x, w.y, w.altitude_m) for w in cleaned.waypoints] == [(10.0, 0.0, 6.0)]


def test_deduplicate_waypoints_preserves_non_consecutive_detour():
    plan = FlightPlan(
        return_altitude_m=6.0,
        waypoints=[
            PlannedWaypoint(x=10.0, y=18.0, altitude_m=6.0, purpose="east_detour"),
            PlannedWaypoint(x=0.0, y=30.0, altitude_m=6.0, purpose="target"),
            PlannedWaypoint(x=10.0, y=18.0, altitude_m=6.0, purpose="east_return"),
        ],
    )
    cleaned, removed = _deduplicate_waypoints(
        plan, {"is_armed": False, "x": 0.0, "y": 0.0, "altitude_m": 0.0}
    )
    assert removed == []
    assert len(cleaned.waypoints) == 3


def test_mission_planner_executes_without_redundant_origin_waypoints():
    model = _ScriptedChatModel(
        responses=[
            _plan_call(
                "plan_redundant",
                waypoints=[
                    {"x": 0.0, "y": 0.0, "altitude_m": 5.0, "purpose": "origin"},
                    {"x": 10.0, "y": 0.0, "altitude_m": 6.0, "purpose": "target"},
                    {"x": 10.0, "y": 0.0, "altitude_m": 6.0, "purpose": "dup"},
                    {"x": 0.0, "y": 0.0, "altitude_m": 6.0, "purpose": "home"},
                ],
                return_altitude_m=6.0,
            )
        ]
    )
    final_state = asyncio.run(
        run_mission(
            goal="Fly to (10, 0) at 6m and return.",
            sim_mode="mock",
            max_replans=2,
            model=model,
        )
    )
    assert final_state["status"] == "completed"
    assert final_state["executed_results"][0]["step"] == {
        "type": "takeoff",
        "altitude_m": DEFAULT_TAKEOFF_ALTITUDE_M,
    }
    assert [e["step"]["type"] for e in final_state["executed_results"]] == [
        "takeoff",
        "goto_waypoint",
        "return_to_base",
    ]
