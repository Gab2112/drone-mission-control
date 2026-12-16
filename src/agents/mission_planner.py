from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from dotenv import load_dotenv
from fastmcp import Client
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.mcp_tools import _call_and_await_operation, _extract_payload
from src.mcp_server import drone_tools
from src.utils.console import get_script_printer

load_dotenv()

log = get_script_printer(Path(__file__))

SYSTEM_PROMPT = """You are an Autonomous Drone Mission Planner operating in a local ENU frame (x=East, y=North, altitude_m=Up from Home (0, 0, 0)).

Your job is to generate a COMPLETE, SAFE round-trip flight plan by calling `submit_flight_plan`:
- `reasoning`: (Generate FIRST) Step-by-step spatial check of every segment against geofence, NFZs, and buildings.
- `takeoff_altitude_m`: vertical climb altitude at (0, 0) within [min_altitude_m, max_altitude_m].
- `waypoints`: ordered list of `{x, y, altitude_m, purpose}` waypoints to complete the mission.
- `return_altitude_m`: cruise altitude to return to (0, 0) before vertical landing (default 6.0m).

Flight Trajectory Sequence (all straight-line 3D segments are validated):
Home(0,0,0) -> Takeoff(0,0,takeoff_altitude_m) -> waypoints[0] -> ... -> waypoints[N] -> Return(0,0,return_altitude_m) -> Land(0,0,0).

Hard Safety Rules:
1. GEOFENCE: Every waypoint and altitude must stay strictly inside [min_x_m, max_x_m], [min_y_m, max_y_m], and [min_altitude_m, max_altitude_m].
2. NO-FLY ZONES (NFZ): Every straight-line 3D segment must remain strictly outside all NFZ `effective_radius_m` cylinders at ALL altitudes (no overflight allowed). Route around them using tangent/corner waypoints with extra clearance.
3. BUILDINGS: You may route around buildings OR overfly them. To overfly a building safely:
   - Never climb or descend diagonally inside its `(center +/- half_size + safety_margin_m)` footprint.
   - Place an entry waypoint OUTSIDE the footprint already at `altitude_m >= safe_overflight_altitude_m`.
   - Place an exit waypoint OUTSIDE the opposite side of the footprint at `altitude_m >= safe_overflight_altitude_m` before descending.
4. DETERMINISTIC VALIDATION LOOP: `SafetyController` verifies the entire trajectory before takeoff. If rejected, inspect `reason_code`, `failed_step_index`, and `message`, identify the exact colliding segment, apply a decisive geometric detour (not a tiny 0.5m tweak), and call `submit_flight_plan` again."""

class PlannedWaypoint(BaseModel):
    """Single 3D ENU waypoint inside a proposed flight plan."""

    x: float = Field(description="East coordinate in meters relative to Home.")
    y: float = Field(description="North coordinate in meters relative to Home.")
    altitude_m: float = Field(description="Target altitude in meters above Home.")
    purpose: str = Field(default="", description="Short reason for this waypoint.")


class FlightPlan(BaseModel):
    """Complete round-trip flight plan validated prior to execution."""

    takeoff_altitude_m: float = Field(
        default=6.0, description="Takeoff altitude in meters."
    )
    waypoints: list[PlannedWaypoint] = Field(
        default_factory=list,
        description="Ordered sequence of waypoints before returning to Home.",
    )
    return_altitude_m: float = Field(
        default=6.0,
        description="Safe altitude in meters for returning to Home (0, 0) before landing.",
    )
    reasoning: str = Field(default="", description="Brief route safety rationale.")


@tool(args_schema=FlightPlan)
def submit_flight_plan(
    reasoning: str = "",
    takeoff_altitude_m: float = 6.0,
    waypoints: list[PlannedWaypoint] | None = None,
    return_altitude_m: float = 6.0,
) -> str:
    """Submit a complete round-trip flight plan for deterministic pre-flight validation."""
    return "submitted"


class MissionState(TypedDict):
    """State carried across the Plan -> Validate -> Execute Step-by-Step graph."""

    messages: Annotated[list[AnyMessage], add_messages]
    mission_goal: str
    site_map: dict[str, Any]
    telemetry: dict[str, Any]
    proposed_plan: dict[str, Any] | None
    last_plan_tool_call_id: str | None
    plan_approved: bool
    execution_steps: list[dict[str, Any]]
    current_step_idx: int
    executed_results: list[dict[str, Any]]
    replan_count: int
    max_replans: int
    status: str
    final_summary: str


def create_ollama_model(
    model_name: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
) -> ChatOllama:
    """Create a ChatOllama client configured from environment variables."""
    resolved_model = model_name or os.getenv("OLLAMA_MODEL", "QwenModel:latest")
    resolved_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    log(f"Initializing ChatOllama model={resolved_model!r} base_url={resolved_url!r}")
    return ChatOllama(
        model=resolved_model,
        base_url=resolved_url,
        temperature=temperature,
    )


def _parse_plan_from_response(response: Any) -> tuple[FlightPlan | None, str | None, str | None]:
    """Extract FlightPlan from `submit_flight_plan` tool call or raw JSON text."""
    tool_calls = getattr(response, "tool_calls", None) or []
    for tc in tool_calls:
        if tc.get("name") == "submit_flight_plan":
            try:
                return FlightPlan.model_validate(tc.get("args") or {}), tc.get("id"), None
            except ValidationError as exc:
                return None, tc.get("id"), f"Invalid submit_flight_plan arguments: {exc}"

    raw_content = getattr(response, "content", "")
    if isinstance(raw_content, str) and "{" in raw_content:
        start = raw_content.find("{")
        end = raw_content.rfind("}")
        if end > start:
            try:
                data = json.loads(raw_content[start : end + 1])
                return FlightPlan.model_validate(data), None, None
            except (json.JSONDecodeError, ValidationError) as exc:
                return None, None, f"Could not parse JSON FlightPlan: {exc}"

    return None, None, "Planner did not call `submit_flight_plan` with a valid FlightPlan."


def _build_execution_steps(plan: FlightPlan, telemetry: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    already_airborne = bool(telemetry.get("is_armed")) and float(telemetry.get("altitude_m") or 0.0) > 0.3
    if not already_airborne:
        steps.append({"type": "takeoff", "altitude_m": float(plan.takeoff_altitude_m)})
    for wp in plan.waypoints:
        steps.append(
            {
                "type": "goto_waypoint",
                "x": float(wp.x),
                "y": float(wp.y),
                "altitude_m": float(wp.altitude_m),
                "purpose": wp.purpose,
            }
        )
    steps.append({"type": "return_to_base", "safe_altitude_m": float(plan.return_altitude_m)})
    return steps


def build_mission_graph(
    model: BaseChatModel,
    client: Client,
    system_prompt: str = SYSTEM_PROMPT,
    operation_timeout_s: float = 45.0,
):
    """Compile the Plan-First -> Validate-All -> Execute-Step-by-Step LangGraph workflow."""
    planner_llm = model.bind_tools([submit_flight_plan])

    async def observe_node(state: MissionState) -> dict[str, Any]:
        log("Observing industrial site map and current telemetry via MCP...")
        site_res = _extract_payload(await client.call_tool("get_site_map", {}))
        tel_res = _extract_payload(await client.call_tool("get_telemetry", {}))

        site_map = (site_res.get("evidence") or {}).get("site_map", {})
        telemetry = (tel_res.get("evidence") or {}).get("telemetry", {})
        log(
            f"Observed state: pos=({telemetry.get('x')}, {telemetry.get('y')}, "
            f"{telemetry.get('altitude_m')}m), batt={telemetry.get('battery_pct')}%, "
            f"armed={telemetry.get('is_armed')}"
        )

        context_msg = HumanMessage(
            content=(
                f"Mission Goal: {state['mission_goal']}\n\n"
                f"Site Map:\n{json.dumps(site_map, indent=2)}\n\n"
                f"Current Telemetry:\n{json.dumps(telemetry, indent=2)}\n\n"
                "Call `submit_flight_plan` with a complete safe flight plan."
            )
        )
        return {
            "site_map": site_map,
            "telemetry": telemetry,
            "messages": [context_msg],
            "status": "planning",
        }

    async def propose_plan_node(state: MissionState) -> dict[str, Any]:
        attempt = state.get("replan_count", 0) + 1
        log(f"Proposing flight plan (attempt {attempt}/{state.get('max_replans', 4)})...")
        conversation = [SystemMessage(content=system_prompt), *state["messages"]]
        response = await planner_llm.ainvoke(conversation)
        plan, tool_call_id, parse_err = _parse_plan_from_response(response)

        if plan is None:
            log(f"Plan proposal parse error: {parse_err}")
            return {
                "messages": [response],
                "proposed_plan": None,
                "last_plan_tool_call_id": tool_call_id,
                "plan_approved": False,
            }

        log(
            f"Proposed plan: takeoff={plan.takeoff_altitude_m}m, "
            f"waypoints={len(plan.waypoints)}, return={plan.return_altitude_m}m"
        )
        return {
            "messages": [response],
            "proposed_plan": plan.model_dump(),
            "last_plan_tool_call_id": tool_call_id,
            "plan_approved": False,
        }

    async def validate_plan_node(state: MissionState) -> dict[str, Any]:
        replan_count = state.get("replan_count", 0)
        tool_call_id = state.get("last_plan_tool_call_id")
        raw_plan = state.get("proposed_plan")

        if raw_plan is None:
            new_replans = replan_count + 1
            feedback = (
                "No valid `submit_flight_plan` call was provided. "
                "Please call `submit_flight_plan` with valid numeric coordinates."
            )
            msg: AnyMessage = (
                ToolMessage(tool_call_id=tool_call_id, content=feedback)
                if tool_call_id
                else HumanMessage(content=feedback)
            )
            return {
                "messages": [msg],
                "plan_approved": False,
                "replan_count": new_replans,
            }

        plan = FlightPlan.model_validate(raw_plan)
        tel_res = _extract_payload(await client.call_tool("get_telemetry", {}))
        telemetry = (tel_res.get("evidence") or {}).get("telemetry", state.get("telemetry", {}))
        already_airborne = bool(telemetry.get("is_armed")) and float(telemetry.get("altitude_m") or 0.0) > 0.3

        val_res = _extract_payload(
            await client.call_tool(
                "validate_mission_plan",
                {
                    "waypoints": [
                        {"x": wp.x, "y": wp.y, "altitude_m": wp.altitude_m}
                        for wp in plan.waypoints
                    ],
                    "takeoff_altitude_m": None if already_airborne else plan.takeoff_altitude_m,
                    "return_altitude_m": plan.return_altitude_m,
                },
            )
        )

        if val_res.get("approved") is True:
            steps = _build_execution_steps(plan, telemetry)
            ev = val_res.get("evidence") or {}
            log(
                f"Full plan APPROVED ({len(steps)} steps, "
                f"est_dist={ev.get('estimated_total_distance_m')}m, "
                f"est_end_batt={ev.get('estimated_remaining_battery_pct')}%)."
            )
            ack = json.dumps({"approved": True, "message": val_res.get("message"), "steps": len(steps)})
            msg = (
                ToolMessage(tool_call_id=tool_call_id, content=ack)
                if tool_call_id
                else HumanMessage(content=ack)
            )
            return {
                "messages": [msg],
                "telemetry": telemetry,
                "plan_approved": True,
                "execution_steps": steps,
                "current_step_idx": 0,
                "status": "executing",
            }

        new_replans = replan_count + 1
        ev = val_res.get("evidence") or {}
        log(
            f"Full plan REJECTED (replan {new_replans}/{state.get('max_replans', 4)}) "
            f"[{val_res.get('reason_code')} at step {ev.get('failed_step_index')} "
            f"({ev.get('failed_step_type')})]: {val_res.get('message')}"
        )
        rejection_payload = {
            "approved": False,
            "reason_code": val_res.get("reason_code"),
            "failed_step_index": ev.get("failed_step_index"),
            "failed_step_type": ev.get("failed_step_type"),
            "message": val_res.get("message"),
            "instruction": "Revise your flight plan to avoid the violation and call `submit_flight_plan` again.",
        }
        msg = (
            ToolMessage(tool_call_id=tool_call_id, content=json.dumps(rejection_payload))
            if tool_call_id
            else HumanMessage(content=json.dumps(rejection_payload))
        )
        return {
            "messages": [msg],
            "telemetry": telemetry,
            "plan_approved": False,
            "replan_count": new_replans,
        }

    async def execute_step_node(state: MissionState) -> dict[str, Any]:
        steps = state["execution_steps"]
        idx = state["current_step_idx"]
        step = steps[idx]
        step_type = step["type"]

        log(f"Executing step {idx + 1}/{len(steps)}: {step}")
        if step_type == "takeoff":
            res = await _call_and_await_operation(
                client,
                "takeoff",
                {"altitude_m": step["altitude_m"]},
                timeout_s=operation_timeout_s,
            )
        elif step_type == "goto_waypoint":
            res = await _call_and_await_operation(
                client,
                "goto_waypoint",
                {"x": step["x"], "y": step["y"], "altitude_m": step["altitude_m"]},
                timeout_s=operation_timeout_s,
            )
        elif step_type == "return_to_base":
            res = await _call_and_await_operation(
                client,
                "return_to_base",
                {"safe_altitude_m": step["safe_altitude_m"]},
                timeout_s=operation_timeout_s,
            )
        else:
            raise ValueError(f"Unsupported execution step type: {step_type}")

        results = [*state.get("executed_results", []), {"step_index": idx, "step": step, "result": res}]
        tel = (res.get("evidence") or {}).get("telemetry", state.get("telemetry", {}))

        if res.get("status") == "completed" and res.get("approved") is True:
            log(
                f"Step {idx + 1}/{len(steps)} completed: "
                f"pos=({tel.get('x')}, {tel.get('y')}, {tel.get('altitude_m')}m), "
                f"batt={tel.get('battery_pct')}%"
            )
            return {
                "executed_results": results,
                "current_step_idx": idx + 1,
                "telemetry": tel,
            }

        new_replans = state.get("replan_count", 0) + 1
        log(
            f"Step {idx + 1}/{len(steps)} interrupted ({res.get('status')}, "
            f"{res.get('reason_code')}): {res.get('message')}"
        )
        tel_res = _extract_payload(await client.call_tool("get_telemetry", {}))
        fresh_tel = (tel_res.get("evidence") or {}).get("telemetry", tel)
        replan_msg = HumanMessage(
            content=(
                f"Execution of step {idx + 1} ({step}) failed/rejected at runtime: "
                f"reason_code={res.get('reason_code')}, message={res.get('message')}.\n"
                f"Current Telemetry:\n{json.dumps(fresh_tel, indent=2)}\n"
                "Propose an updated `submit_flight_plan` for the remaining mission."
            )
        )
        return {
            "executed_results": results,
            "telemetry": fresh_tel,
            "plan_approved": False,
            "replan_count": new_replans,
            "messages": [replan_msg],
        }

    async def abort_land_node(state: MissionState) -> dict[str, Any]:
        log("Aborting mission safely (replan budget exhausted or unrecoverable error).")
        tel_res = _extract_payload(await client.call_tool("get_telemetry", {}))
        telemetry = (tel_res.get("evidence") or {}).get("telemetry", {})
        if telemetry.get("is_armed") or float(telemetry.get("altitude_m") or 0.0) > 0.3:
            log("Drone is airborne during abort; dispatching emergency land...")
            await _call_and_await_operation(
                client, "land", {}, timeout_s=operation_timeout_s
            )
        return {"status": "aborted"}

    async def summarize_node(state: MissionState) -> dict[str, Any]:
        tel_res = _extract_payload(await client.call_tool("get_telemetry", {}))
        status_res = _extract_payload(await client.call_tool("get_drone_status", {}))
        telemetry = (tel_res.get("evidence") or {}).get("telemetry", {})
        flight_mode = (
            (status_res.get("evidence") or {})
            .get("drone_status", {})
            .get("flight_mode", "unknown")
        )
        final_status = "aborted" if state.get("status") == "aborted" else "completed"
        summary = (
            f"Mission {final_status}: executed {len(state.get('executed_results', []))} step(s), "
            f"replans={state.get('replan_count', 0)}, flight_mode={flight_mode}, "
            f"final_pos=({telemetry.get('x')}, {telemetry.get('y')}, {telemetry.get('altitude_m')}m), "
            f"battery={telemetry.get('battery_pct')}%."
        )
        log(summary)
        return {
            "telemetry": telemetry,
            "status": final_status,
            "final_summary": summary,
        }

    def route_after_validate(
        state: MissionState,
    ) -> Literal["execute_step", "propose_plan", "abort_land"]:
        if state.get("plan_approved"):
            return "execute_step"
        if state.get("replan_count", 0) < state.get("max_replans", 4):
            return "propose_plan"
        return "abort_land"

    def route_after_execute(
        state: MissionState,
    ) -> Literal["execute_step", "propose_plan", "abort_land", "summarize"]:
        if not state.get("plan_approved"):
            if state.get("replan_count", 0) < state.get("max_replans", 4):
                return "propose_plan"
            return "abort_land"
        if state.get("current_step_idx", 0) < len(state.get("execution_steps", [])):
            return "execute_step"
        return "summarize"

    graph = StateGraph(MissionState)
    graph.add_node("observe", observe_node)
    graph.add_node("propose_plan", propose_plan_node)
    graph.add_node("validate_plan", validate_plan_node)
    graph.add_node("execute_step", execute_step_node)
    graph.add_node("abort_land", abort_land_node)
    graph.add_node("summarize", summarize_node)

    graph.add_edge(START, "observe")
    graph.add_edge("observe", "propose_plan")
    graph.add_edge("propose_plan", "validate_plan")
    graph.add_conditional_edges(
        "validate_plan",
        route_after_validate,
        {
            "execute_step": "execute_step",
            "propose_plan": "propose_plan",
            "abort_land": "abort_land",
        },
    )
    graph.add_conditional_edges(
        "execute_step",
        route_after_execute,
        {
            "execute_step": "execute_step",
            "propose_plan": "propose_plan",
            "abort_land": "abort_land",
            "summarize": "summarize",
        },
    )
    graph.add_edge("abort_land", "summarize")
    graph.add_edge("summarize", END)

    return graph.compile()


async def run_mission(
    goal: str,
    sim_mode: str | None = None,
    max_replans: int = 4,
    model: BaseChatModel | None = None,
) -> MissionState:
    """Run an autonomous drone mission via Plan-First -> Validate-All -> Step-by-Step Execution."""
    resolved_mode = (sim_mode or os.getenv("SIM_MODE", "mock")).strip().lower()
    os.environ["SIM_MODE"] = resolved_mode
    drone_tools.reset_controller(sim_mode=resolved_mode)

    log(f"Starting mission (SIM_MODE={resolved_mode}, max_replans={max_replans}): {goal}")
    llm = model if model is not None else create_ollama_model()

    try:
        async with Client(drone_tools.mcp) as client:
            app = build_mission_graph(llm, client)
            initial_state: MissionState = {
                "messages": [],
                "mission_goal": goal,
                "site_map": {},
                "telemetry": {},
                "proposed_plan": None,
                "last_plan_tool_call_id": None,
                "plan_approved": False,
                "execution_steps": [],
                "current_step_idx": 0,
                "executed_results": [],
                "replan_count": 0,
                "max_replans": max_replans,
                "status": "planning",
                "final_summary": "",
            }
            recursion_limit = max(40, max_replans * 4 + 25)
            final_state: MissionState = await app.ainvoke(
                initial_state, config={"recursion_limit": recursion_limit}
            )
            return final_state
    finally:
        await drone_tools.get_controller().shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Plan-First -> Validate-All -> Execute-Step-by-Step LangGraph planner."
    )
    parser.add_argument(
        "--goal",
        default=(
            "Inspect the site map, take off to 6m, fly to (10, 0) at 6m, "
            "then return safely to base and land."
        ),
        help="Natural language mission goal.",
    )
    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        default=os.getenv("SIM_MODE", "mock").strip().lower(),
        help="Simulation mode: 'mock' (in-memory) or 'live' (PX4 SITL + Gazebo).",
    )
    parser.add_argument(
        "--max-replans",
        type=int,
        default=4,
        help="Maximum plan rejections before aborting safely.",
    )
    args = parser.parse_args()
    asyncio.run(
        run_mission(goal=args.goal, sim_mode=args.mode, max_replans=args.max_replans)
    )


if __name__ == "__main__":
    main()
