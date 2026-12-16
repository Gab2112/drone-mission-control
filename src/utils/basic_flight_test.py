import asyncio
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from mavsdk import System

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.console import get_script_printer

load_dotenv()
log = get_script_printer(Path(__file__))


def metri_a_gps(x_est: float, y_nord: float, home_lat: float, home_lon: float) -> tuple[float, float]:
    """Converte metri locali (x=Est, y=Nord) in coordinate GPS rispetto alla Home."""
    r_terra = 6378137.0
    lat = home_lat + math.degrees(y_nord / r_terra)
    lon = home_lon + math.degrees(x_est / (r_terra * math.cos(math.radians(home_lat))))
    return lat, lon


async def main():
    connection_url = os.getenv("PX4_CONNECTION_URL", "udpin://0.0.0.0:14540")
    drone = System()
    log(f"[1/6] Connessione a PX4 su {connection_url}...")
    await drone.connect(system_address=connection_url)

    async for state in drone.core.connection_state():
        if state.is_connected:
            log(" -> Drone connesso.")
            break

    log(" -> Attesa preflight checks (GPS, Home, assetto EKF2)...")
    async for health in drone.telemetry.health():
        if (
            health.is_global_position_ok
            and health.is_home_position_ok
            and health.is_armable
        ):
            log(" -> Drone pronto e armabile!")
            break

    async for pos in drone.telemetry.position():
        home_lat = pos.latitude_deg
        home_lon = pos.longitude_deg
        home_abs_alt = pos.absolute_altitude_m
        break

    # 1. Armamento e decollo
    log("[2/6] Armamento e decollo a 5m...")
    await drone.action.set_takeoff_altitude(5.0)
    await drone.action.arm()
    await drone.action.takeoff()
    await asyncio.sleep(8)

    # 2. Movimento 1: 12m a Est (x=12, y=0, z=5)
    lat, lon = metri_a_gps(12.0, 0.0, home_lat, home_lon)
    log("[3/6] Movimento 1 -> Est (x=+12m, y=0m, z=5m)...")
    await drone.action.goto_location(lat, lon, home_abs_alt + 5.0, 0.0)
    await asyncio.sleep(9)

    # 3. Movimento 2: 12m a Nord e salita a 10m (x=12, y=12, z=10)
    lat, lon = metri_a_gps(12.0, 12.0, home_lat, home_lon)
    log("[4/6] Movimento 2 -> Nord-Est (x=+12m, y=+12m, z=10m)...")
    await drone.action.goto_location(lat, lon, home_abs_alt + 10.0, 90.0)
    await asyncio.sleep(10)

    # 4. Movimento 3: 24m verso Sud (x=12, y=-12, z=6)
    lat, lon = metri_a_gps(12.0, -12.0, home_lat, home_lon)
    log("[5/6] Movimento 3 -> Sud-Est (x=+12m, y=-12m, z=6m)...")
    await drone.action.goto_location(lat, lon, home_abs_alt + 6.0, 180.0)
    await asyncio.sleep(12)

    # 5. Ritorno alla Home (0, 0) a quota sicura 6m e atterraggio
    log("[6/6] Ritorno alla base a quota sicura (6m) e atterraggio...")
    await drone.action.goto_location(home_lat, home_lon, home_abs_alt + 6.0, 0.0)
    await asyncio.sleep(10)
    await drone.action.land()
    await asyncio.sleep(10)
    log("Sequenza completata!")


if __name__ == "__main__":
    asyncio.run(main())
