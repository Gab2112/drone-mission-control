from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastmcp import Client
from langchain_core.tools import BaseTool, tool

from src.utils.console import get_script_printer

log = get_script_printer(Path(__file__))

TERMINAL_STATUSES = {"completed", "paused", "failed", "aborted", "rejected"}


def _extract_payload(result: Any) -> dict[str, Any]:
    """Extract structured JSON dict from a FastMCP CallToolResult."""
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    content = getattr(result, "content", None) or []
    for block in content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"raw_text": text}
    return {"result": str(result)}


async def _call_and_await_operation(
    client: Client,
    tool_name: str,
    arguments: dict[str, Any],
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    """Dispatch an async flight tool via MCP and poll until terminal status."""
    log(f"Calling MCP tool '{tool_name}' with args={arguments}")
    dispatch_res = _extract_payload(await client.call_tool(tool_name, arguments))

    if dispatch_res.get("status") != "accepted":
        log(
            f"Tool '{tool_name}' did not start: status={dispatch_res.get('status')} "
            f"reason={dispatch_res.get('reason_code')} msg={dispatch_res.get('message')}"
        )
        return dispatch_res

    op_id = dispatch_res.get("operation_id")
    if not op_id:
        return dispatch_res

    deadline = asyncio.get_running_loop().time() + timeout_s
    while True:
        progress = _extract_payload(
            await client.call_tool("get_mission_progress", {"operation_id": op_id})
        )
        status = progress.get("status")
        if status in TERMINAL_STATUSES:
            telemetry = (progress.get("evidence") or {}).get("telemetry")
            log(
                f"Operation '{op_id}' ({tool_name}) finished with status={status}, "
                f"reason={progress.get('reason_code')}, telemetry={telemetry}"
            )
            return progress
        if asyncio.get_running_loop().time() >= deadline:
            log(f"Operation '{op_id}' ({tool_name}) timed out after {timeout_s}s.")
            return {
                "status": "failed",
                "approved": False,
                "operation_id": op_id,
                "reason_code": "POLL_TIMEOUT",
                "message": f"Timeout polling operation {op_id} after {timeout_s}s.",
                "evidence": progress.get("evidence", {}),
            }
        await asyncio.sleep(0.05)


def build_drone_tools(client: Client, operation_timeout_s: float = 45.0) -> list[BaseTool]:
    """Build LangChain tools backed by an open FastMCP Client session."""

    @tool
    async def get_site_map() -> dict[str, Any]:
        """Get industrial site boundaries, No-Fly Zones, and buildings with safe overflight altitudes."""
        log("Calling MCP tool 'get_site_map'")
        return _extract_payload(await client.call_tool("get_site_map", {}))

    @tool
    async def get_telemetry() -> dict[str, Any]:
        """Get current drone local ENU position (x, y, altitude_m), battery_pct, is_armed, and freshness."""
        log("Calling MCP tool 'get_telemetry'")
        return _extract_payload(await client.call_tool("get_telemetry", {}))

    @tool
    async def get_drone_status() -> dict[str, Any]:
        """Get aggregated drone flight mode, active operation, and failsafe state."""
        log("Calling MCP tool 'get_drone_status'")
        return _extract_payload(await client.call_tool("get_drone_status", {}))

    @tool
    async def takeoff(altitude_m: float) -> dict[str, Any]:
        """Arm the drone and take off to altitude_m (in meters). Validated by SafetyController."""
        return await _call_and_await_operation(
            client, "takeoff", {"altitude_m": altitude_m}, timeout_s=operation_timeout_s
        )

    @tool
    async def goto_waypoint(x: float, y: float, altitude_m: float) -> dict[str, Any]:
        """Fly to local ENU coordinates (x East, y North, altitude_m).

        Checks both target and 3D straight-line trajectory via SafetyController.
        If status is 'rejected', read reason_code and message and replan a safe path.
        """
        return await _call_and_await_operation(
            client,
            "goto_waypoint",
            {"x": x, "y": y, "altitude_m": altitude_m},
            timeout_s=operation_timeout_s,
        )

    @tool
    async def return_to_base(safe_altitude_m: float = 6.0) -> dict[str, Any]:
        """Return to Home (0, 0) at safe_altitude_m and land safely."""
        return await _call_and_await_operation(
            client,
            "return_to_base",
            {"safe_altitude_m": safe_altitude_m},
            timeout_s=operation_timeout_s,
        )

    @tool
    async def land() -> dict[str, Any]:
        """Land immediately at the current (x, y) position."""
        return await _call_and_await_operation(
            client, "land", {}, timeout_s=operation_timeout_s
        )

    @tool
    async def pause_mission(reason: str = "Agent requested pause") -> dict[str, Any]:
        """Pause any active navigation and hold position in hover."""
        log(f"Calling MCP tool 'pause_mission' reason={reason!r}")
        return _extract_payload(
            await client.call_tool("pause_mission", {"reason": reason})
        )

    @tool
    async def validate_mission_plan(
        waypoints: list[dict[str, float]],
        takeoff_altitude_m: float | None = 6.0,
        return_altitude_m: float = 6.0,
    ) -> dict[str, Any]:
        """Validate an entire mission plan (takeoff, waypoints, return, battery) without moving the drone."""
        log(
            f"Calling MCP tool 'validate_mission_plan' waypoints={len(waypoints)} "
            f"takeoff={takeoff_altitude_m} return={return_altitude_m}"
        )
        return _extract_payload(
            await client.call_tool(
                "validate_mission_plan",
                {
                    "waypoints": waypoints,
                    "takeoff_altitude_m": takeoff_altitude_m,
                    "return_altitude_m": return_altitude_m,
                },
            )
        )

    return [
        get_site_map,
        get_telemetry,
        get_drone_status,
        validate_mission_plan,
        takeoff,
        goto_waypoint,
        return_to_base,
        land,
        pause_mission,
    ]
