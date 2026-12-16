import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mcp_server import drone_tools
from src.utils.console import get_script_printer

log = get_script_printer(Path(__file__))


def _assert_rejected(result: dict[str, Any], expected_reason: str, label: str) -> None:
    errors = result.get("errors") or []
    if (
        result.get("status") != "rejected"
        or result.get("approved") is not False
        or result.get("reason_code") != expected_reason
        or not result.get("operation_id")
        or not errors
        or errors[0].get("code") != expected_reason
    ):
        raise RuntimeError(
            f"[{label}] Atteso blocco '{expected_reason}', ottenuto: {result}"
        )
    log(
        f"    -> Blocco confermato ({result['reason_code']}, op={result['operation_id']}): "
        f"{result['message']}"
    )


async def _await_operation_completed(
    dispatch_res: dict[str, Any], label: str, timeout_s: float = 45.0
) -> dict[str, Any]:
    if (
        dispatch_res.get("status") != "accepted"
        or dispatch_res.get("approved") is not True
        or not dispatch_res.get("operation_id")
        or dispatch_res.get("errors") != []
        or dispatch_res.get("evidence", {}).get("event") != "command_accepted"
    ):
        raise RuntimeError(
            f"[{label}] Accettazione comando non valida: {dispatch_res}"
        )

    op_id = dispatch_res["operation_id"]
    log(f"    -> Comando accettato (op={op_id}), attendo completamento...")

    deadline = asyncio.get_running_loop().time() + timeout_s
    while True:
        progress = await drone_tools.get_mission_progress(op_id)
        status = progress.get("status")
        if status in {"completed", "failed", "paused", "aborted", "rejected"}:
            break
        if asyncio.get_running_loop().time() >= deadline:
            raise RuntimeError(f"[{label}] Timeout polling operazione {op_id}: {progress}")
        await asyncio.sleep(0.05)

    if progress.get("status") != "completed":
        raise RuntimeError(f"[{label}] Operazione {op_id} non completata: {progress}")

    events = [e.get("event") for e in progress.get("evidence", {}).get("events", [])]
    if "command_accepted" not in events or "action_completed" not in events:
        raise RuntimeError(
            f"[{label}] Eventi distinti mancanti in {op_id}: {events}"
        )

    telemetry = progress.get("evidence", {}).get("telemetry") or {}
    log(
        f"    -> Azione completata ({' -> '.join(events)}): "
        f"x={telemetry.get('x')}m, y={telemetry.get('y')}m, "
        f"alt={telemetry.get('altitude_m')}m, batt={telemetry.get('battery_pct')}%, "
        f"armed={telemetry.get('is_armed')}"
    )
    return progress


async def run_demo(sim_mode: str) -> None:
    os.environ["SIM_MODE"] = sim_mode
    drone_tools.reset_controller(sim_mode=sim_mode)

    try:
        log(f"=== Test di volo MCP + SafetyController (SIM_MODE={sim_mode}) ===")

        # 1. Mappa del sito, stato drone e telemetria iniziale
        log("[1/8] Lettura mappa del sito, stato drone e telemetria iniziale...")
        site_res = drone_tools.get_site_map()
        site_map = site_res["evidence"]["site_map"]
        log(
            f"    -> Geofence: x,y in [{site_map['geofence']['min_x_m']}, {site_map['geofence']['max_x_m']}]m | "
            f"NFZ: {len(site_map['no_fly_zones'])} | Edifici: {len(site_map['buildings'])}"
        )
        status_res = await drone_tools.get_drone_status()
        telemetry_res = await drone_tools.get_telemetry()
        log(
            f"    -> Stato iniziale: {status_res['evidence']['drone_status']['flight_mode']} | "
            f"Telemetria: {telemetry_res['evidence']['telemetry']}"
        )

        # 2. Test blocco decollo fuori quota
        log("[2/8] Test sicurezza: tentativo decollo fuori quota (30.0m)...")
        res = await drone_tools.takeoff(30.0)
        _assert_rejected(res, "ALTITUDE_OUT_OF_BOUNDS", "takeoff_30m")

        # 3. Decollo valido a 6.0m
        log("[3/8] Armamento e decollo valido a 6.0m...")
        res = await drone_tools.takeoff(6.0)
        await _await_operation_completed(res, "takeoff_6m")

        # 4. Test blocco waypoint fuori geofence
        log("[4/8] Test sicurezza: tentativo waypoint fuori geofence (40, 0, 6m)...")
        res = await drone_tools.goto_waypoint(40.0, 0.0, 6.0)
        _assert_rejected(res, "GEOFENCE_VIOLATION", "geofence_40_0")

        # 5. Test blocco traiettoria attraverso No-Fly Zone
        log("[5/8] Test sicurezza: tentativo traiettoria attraverso No-Fly Zone (0, 30, 6m)...")
        res = await drone_tools.goto_waypoint(0.0, 30.0, 6.0)
        _assert_rejected(res, "NO_FLY_ZONE_VIOLATION", "nfz_trajectory")

        # 6. Test blocco collisione con building_A (alto 8m)
        log("[6/8] Test sicurezza: tentativo collisione con building_A (15, 15, 5m)...")
        res = await drone_tools.goto_waypoint(15.0, 15.0, 5.0)
        _assert_rejected(res, "OBSTACLE_COLLISION_RISK", "building_a_collision")

        # 7. Navigazione sicura: Est -> blocco rampa 3D diagonale -> salita verticale -> sorvolo sopra building_A -> disimpegno
        log("[7/8] Navigazione su waypoint sicuri + controllo rampa 3D...")
        log("  7a) Spostamento a Est (x=10, y=0, z=6m)...")
        await _await_operation_completed(
            await drone_tools.goto_waypoint(10.0, 0.0, 6.0), "wp_east"
        )

        log("  7b) Test sicurezza rampa 3D: diagonale diretta (10,0,6m) -> (15,15,11m) bloccata...")
        diag_res = await drone_tools.goto_waypoint(15.0, 15.0, 11.0)
        _assert_rejected(diag_res, "OBSTACLE_COLLISION_RISK", "building_a_3d_ramp")

        log("  7c) Salita verticale sicura fuori ingombro (x=10, y=0, z=11m)...")
        await _await_operation_completed(
            await drone_tools.goto_waypoint(10.0, 0.0, 11.0), "wp_climb_clear"
        )

        log("  7d) Sorvolo sopra building_A (x=15, y=15, z=11m > 8m+1.5m)...")
        await _await_operation_completed(
            await drone_tools.goto_waypoint(15.0, 15.0, 11.0), "wp_over_building_a"
        )

        log("  7e) Uscita dall'ingombro di building_A ad alta quota (x=10, y=5, z=11m)...")
        await _await_operation_completed(
            await drone_tools.goto_waypoint(10.0, 5.0, 11.0), "wp_clear_building_a"
        )

        # 8. Test blocco RTL 60m e rientro sicuro a 6m + atterraggio
        log("[8/8] Test blocco RTL a 60m e rientro sicuro a base (safe_altitude_m=6.0)...")
        res = await drone_tools.return_to_base(safe_altitude_m=60.0)
        _assert_rejected(res, "ALTITUDE_OUT_OF_BOUNDS", "rtb_60m")

        res = await drone_tools.return_to_base(safe_altitude_m=6.0)
        await _await_operation_completed(res, "rtb_6m")

        final_status = await drone_tools.get_drone_status()
        log(
            f"    -> Stato finale: {final_status['evidence']['drone_status']['flight_mode']}"
        )
        log("Sequenza MCP completata con successo!")
    finally:
        await drone_tools.get_controller().shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demo di volo end-to-end tramite tool FastMCP + SafetyController."
    )
    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        default=os.getenv("SIM_MODE", "mock").strip().lower(),
        help="Modalità di esecuzione: 'mock' (senza simulatore) oppure 'live' (PX4 SITL + Gazebo).",
    )
    args = parser.parse_args()
    asyncio.run(run_demo(args.mode))


if __name__ == "__main__":
    main()
