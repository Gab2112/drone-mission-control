import argparse
import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mcp_server import drone_tools


def _assert_rejected(result: dict, expected_reason: str, label: str) -> None:
    if result.get("approved") is not False or result.get("reason_code") != expected_reason:
        raise RuntimeError(
            f"[{label}] Atteso blocco '{expected_reason}', ottenuto: {result}"
        )
    print(f"    -> Blocco confermato ({result['reason_code']}): {result['message']}")


def _assert_approved(result: dict, label: str) -> None:
    if result.get("approved") is not True:
        raise RuntimeError(f"[{label}] Comando inattesamente rifiutato: {result}")
    telemetry = result.get("telemetry", {})
    print(
        f"    -> Eseguito: x={telemetry.get('x')}m, y={telemetry.get('y')}m, "
        f"alt={telemetry.get('altitude_m')}m, batt={telemetry.get('battery_pct')}%, "
        f"armed={telemetry.get('is_armed')}"
    )


async def run_demo(sim_mode: str) -> None:
    os.environ["SIM_MODE"] = sim_mode
    drone_tools.reset_controller(sim_mode=sim_mode)

    print(f"=== Test di volo MCP + SafetyController (SIM_MODE={sim_mode}) ===")

    # 1. Mappa del sito e telemetria iniziale
    print("[1/7] Lettura mappa del sito e telemetria iniziale...")
    site_map = drone_tools.get_site_map()
    print(
        f"    -> Geofence: x,y in [{site_map['geofence']['min_x_m']}, {site_map['geofence']['max_x_m']}]m | "
        f"NFZ: {len(site_map['no_fly_zones'])} | Edifici: {len(site_map['buildings'])}"
    )
    telemetry = await drone_tools.get_telemetry()
    print(f"    -> Telemetria iniziale: {telemetry}")

    # 2. Test blocco decollo fuori quota
    print("[2/7] Test sicurezza: tentativo decollo fuori quota (30.0m)...")
    res = await drone_tools.arm_and_takeoff(30.0)
    _assert_rejected(res, "ALTITUDE_OUT_OF_BOUNDS", "takeoff_30m")

    # 3. Decollo valido a 6.0m
    print("[3/7] Armamento e decollo valido a 6.0m...")
    res = await drone_tools.arm_and_takeoff(6.0)
    _assert_approved(res, "takeoff_6m")

    # 4. Test blocco traiettoria attraverso No-Fly Zone
    print("[4/7] Test sicurezza: tentativo traiettoria attraverso No-Fly Zone (0, 30, 6m)...")
    res = await drone_tools.goto_waypoint(0.0, 30.0, 6.0)
    _assert_rejected(res, "NO_FLY_ZONE_VIOLATION", "nfz_trajectory")

    # 5. Test blocco collisione con building_A (alto 8m)
    print("[5/7] Test sicurezza: tentativo collisione con building_A (15, 15, 5m)...")
    res = await drone_tools.goto_waypoint(15.0, 15.0, 5.0)
    _assert_rejected(res, "OBSTACLE_COLLISION_RISK", "building_a_collision")

    # 6. Navigazione sicura: Est -> sorvolo sopra building_A -> disimpegno laterale
    print("[6/7] Navigazione su waypoint sicuri...")
    print("  6a) Spostamento a Est (x=10, y=0, z=6m)...")
    _assert_approved(await drone_tools.goto_waypoint(10.0, 0.0, 6.0), "wp_east")

    print("  6b) Sorvolo sopra building_A (x=15, y=15, z=11m > 8m+1.5m)...")
    _assert_approved(await drone_tools.goto_waypoint(15.0, 15.0, 11.0), "wp_over_building_a")

    print("  6c) Uscita dall'ingombro di building_A ad alta quota (x=10, y=5, z=11m)...")
    _assert_approved(await drone_tools.goto_waypoint(10.0, 5.0, 11.0), "wp_clear_building_a")

    # 7. Test blocco RTL 60m e rientro sicuro a 6m + atterraggio
    print("[7/7] Test blocco RTL a 60m e rientro sicuro a Home (safe_altitude_m=6.0)...")
    res = await drone_tools.return_to_home(safe_altitude_m=60.0)
    _assert_rejected(res, "ALTITUDE_OUT_OF_BOUNDS", "rtl_60m")

    res = await drone_tools.return_to_home(safe_altitude_m=6.0)
    _assert_approved(res, "rtl_6m")
    print("Sequenza MCP completata con successo!")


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
