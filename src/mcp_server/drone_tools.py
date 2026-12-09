from __future__ import annotations

import asyncio
import math
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from fastmcp import FastMCP

from src.safety.controller import SafetyController, SafetyDecision

load_dotenv()

DEFAULT_SYSTEM_ADDRESS = "udpin://0.0.0.0:14540"
VALID_SIM_MODES = {"mock", "live"}


@dataclass
class DroneState:
    """Stato fisico locale del drone (frame ENU rispetto alla Home)."""

    x: float = 0.0
    y: float = 0.0
    altitude_m: float = 0.0
    is_armed: bool = False
    battery_pct: float = 100.0


def _rejected_response(decision: SafetyDecision) -> dict[str, Any]:
    return {
        "approved": False,
        "reason_code": decision.reason_code,
        "message": decision.message,
    }


def _resolve_sim_mode(sim_mode: str | None = None) -> str:
    mode = (sim_mode if sim_mode is not None else os.getenv("SIM_MODE", "mock")).strip().lower()
    if mode not in VALID_SIM_MODES:
        raise ValueError(
            f"SIM_MODE non valido: '{mode}'. Valori supportati: {sorted(VALID_SIM_MODES)}."
        )
    return mode


class DroneMissionController:
    """Gestore dual-mode (mock | live) protetto da SafetyController deterministico."""

    def __init__(
        self,
        sim_mode: str | None = None,
        safety: SafetyController | None = None,
        system_address: str = DEFAULT_SYSTEM_ADDRESS,
    ) -> None:
        self.sim_mode = _resolve_sim_mode(sim_mode)
        self.safety = safety if safety is not None else SafetyController()
        self.system_address = system_address
        self._lock = asyncio.Lock()

        # Stato simulato per modalità mock
        self._mock_state = DroneState()

        # Stato connessione per modalità live (MAVSDK)
        self._drone: Any = None
        self._connected: bool = False
        self._home_lat: float | None = None
        self._home_lon: float | None = None
        self._home_abs_alt: float | None = None

    def get_site_map(self) -> dict[str, Any]:
        """Restituisce la mappa del sito industriale sincronizzata con SafetyController."""
        return {
            "geofence": {
                "min_x_m": -self.safety.max_x,
                "max_x_m": self.safety.max_x,
                "min_y_m": -self.safety.max_y,
                "max_y_m": self.safety.max_y,
                "min_altitude_m": self.safety.min_alt,
                "max_altitude_m": self.safety.max_alt,
                "safety_margin_m": self.safety.safety_margin_m,
            },
            "no_fly_zones": [
                {
                    "name": nfz.name,
                    "center_x": nfz.center_x,
                    "center_y": nfz.center_y,
                    "radius_m": nfz.radius_m,
                    "effective_radius_m": nfz.radius_m + self.safety.safety_margin_m,
                }
                for nfz in self.safety.no_fly_zones
            ],
            "buildings": [
                {
                    "name": b.name,
                    "center_x": b.center_x,
                    "center_y": b.center_y,
                    "half_x": b.half_x,
                    "half_y": b.half_y,
                    "size_x_m": b.half_x * 2.0,
                    "size_y_m": b.half_y * 2.0,
                    "height_m": b.height_m,
                    "safe_overflight_altitude_m": b.height_m + self.safety.safety_margin_m,
                }
                for b in self.safety.buildings
            ],
        }

    async def _ensure_live_connected(self) -> None:
        if self._connected and self._drone is not None:
            return

        from mavsdk import System

        drone = System()
        await drone.connect(system_address=self.system_address)

        async for state in drone.core.connection_state():
            if state.is_connected:
                break

        async for health in drone.telemetry.health():
            if (
                health.is_global_position_ok
                and health.is_home_position_ok
                and health.is_armable
            ):
                break

        home_lat: float | None = None
        home_lon: float | None = None
        home_abs_alt: float | None = None

        async for home in drone.telemetry.home():
            home_lat = float(home.latitude_deg)
            home_lon = float(home.longitude_deg)
            home_abs_alt = float(home.absolute_altitude_m)
            break

        if home_lat is None or home_lon is None or home_abs_alt is None:
            async for pos in drone.telemetry.position():
                home_lat = float(pos.latitude_deg)
                home_lon = float(pos.longitude_deg)
                home_abs_alt = float(pos.absolute_altitude_m)
                break

        self._drone = drone
        self._home_lat = home_lat
        self._home_lon = home_lon
        self._home_abs_alt = home_abs_alt
        self._connected = True

    async def _read_state(self) -> DroneState:
        if self.sim_mode == "mock":
            return DroneState(
                x=self._mock_state.x,
                y=self._mock_state.y,
                altitude_m=self._mock_state.altitude_m,
                is_armed=self._mock_state.is_armed,
                battery_pct=self._mock_state.battery_pct,
            )

        await self._ensure_live_connected()
        assert self._home_lat is not None and self._home_lon is not None

        pos = None
        async for p in self._drone.telemetry.position():
            pos = p
            break

        batt = None
        async for b in self._drone.telemetry.battery():
            batt = b
            break

        is_armed = False
        async for armed in self._drone.telemetry.armed():
            is_armed = bool(armed)
            break

        if pos is None:
            raise RuntimeError("Telemetria di posizione MAVSDK non disponibile.")

        x, y = SafetyController.gps_to_local_xy(
            float(pos.latitude_deg),
            float(pos.longitude_deg),
            self._home_lat,
            self._home_lon,
        )
        battery_pct = 100.0
        if batt is not None and not math.isnan(float(batt.remaining_percent)):
            battery_pct = float(batt.remaining_percent)

        return DroneState(
            x=x,
            y=y,
            altitude_m=float(pos.relative_altitude_m),
            is_armed=is_armed,
            battery_pct=battery_pct,
        )

    def _format_telemetry(self, state: DroneState) -> dict[str, Any]:
        return {
            "x": round(state.x, 3),
            "y": round(state.y, 3),
            "altitude_m": round(state.altitude_m, 3),
            "battery_pct": round(state.battery_pct, 2),
            "is_armed": state.is_armed,
            "sim_mode": self.sim_mode,
        }

    async def _wait_for_altitude(self, target_alt_m: float, timeout_s: float = 25.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_s
        async for pos in self._drone.telemetry.position():
            if abs(float(pos.relative_altitude_m) - target_alt_m) <= 0.6:
                return
            if asyncio.get_running_loop().time() >= deadline:
                return

    async def _wait_for_position(
        self, target_x: float, target_y: float, target_alt_m: float, timeout_s: float = 35.0
    ) -> None:
        assert self._home_lat is not None and self._home_lon is not None
        deadline = asyncio.get_running_loop().time() + timeout_s
        async for pos in self._drone.telemetry.position():
            cur_x, cur_y = SafetyController.gps_to_local_xy(
                float(pos.latitude_deg),
                float(pos.longitude_deg),
                self._home_lat,
                self._home_lon,
            )
            horiz_err = math.hypot(target_x - cur_x, target_y - cur_y)
            vert_err = abs(target_alt_m - float(pos.relative_altitude_m))
            if horiz_err <= 0.8 and vert_err <= 0.6:
                return
            if asyncio.get_running_loop().time() >= deadline:
                return

    async def _wait_for_landed(self, timeout_s: float = 30.0) -> None:
        from mavsdk.telemetry import LandedState

        deadline = asyncio.get_running_loop().time() + timeout_s
        async for landed_state in self._drone.telemetry.landed_state():
            if landed_state == LandedState.ON_GROUND:
                return
            if asyncio.get_running_loop().time() >= deadline:
                return

    def _consume_mock_battery(self, distance_m: float, base_cost: float = 0.5) -> None:
        drain = base_cost + distance_m * 0.15
        self._mock_state.battery_pct = max(0.0, self._mock_state.battery_pct - drain)

    async def get_telemetry(self) -> dict[str, Any]:
        async with self._lock:
            state = await self._read_state()
            return self._format_telemetry(state)

    async def arm_and_takeoff(self, altitude_m: float) -> dict[str, Any]:
        async with self._lock:
            state = await self._read_state()
            decision = self.safety.validate_waypoint(
                state.x, state.y, altitude_m, state.battery_pct
            )
            if not decision.approved:
                return _rejected_response(decision)

            if self.sim_mode == "mock":
                delta_z = abs(altitude_m - self._mock_state.altitude_m)
                self._mock_state.is_armed = True
                self._mock_state.altitude_m = float(altitude_m)
                self._consume_mock_battery(delta_z, base_cost=1.0)
            else:
                await self._drone.action.set_takeoff_altitude(float(altitude_m))
                if not state.is_armed:
                    await self._drone.action.arm()
                await self._drone.action.takeoff()
                await self._wait_for_altitude(float(altitude_m))

            updated = await self._read_state()
            return {
                "approved": True,
                "reason_code": "APPROVED",
                "message": f"Drone armato e decollato a {altitude_m:.1f}m.",
                "telemetry": self._format_telemetry(updated),
            }

    async def goto_waypoint(self, x: float, y: float, altitude_m: float) -> dict[str, Any]:
        async with self._lock:
            state = await self._read_state()
            decision = self.safety.validate_trajectory(
                state.x, state.y, x, y, altitude_m, state.battery_pct
            )
            if not decision.approved:
                return _rejected_response(decision)

            if not state.is_armed:
                return {
                    "approved": False,
                    "reason_code": "DRONE_NOT_ARMED",
                    "message": "Il drone non è armato. Eseguire arm_and_takeoff prima di navigare.",
                }

            if self.sim_mode == "mock":
                dist = math.sqrt(
                    (x - self._mock_state.x) ** 2
                    + (y - self._mock_state.y) ** 2
                    + (altitude_m - self._mock_state.altitude_m) ** 2
                )
                self._mock_state.x = float(x)
                self._mock_state.y = float(y)
                self._mock_state.altitude_m = float(altitude_m)
                self._consume_mock_battery(dist, base_cost=0.2)
            else:
                assert (
                    self._home_lat is not None
                    and self._home_lon is not None
                    and self._home_abs_alt is not None
                )
                target_lat, target_lon = SafetyController.local_xy_to_gps(
                    float(x), float(y), self._home_lat, self._home_lon
                )
                dx = float(x) - state.x
                dy = float(y) - state.y
                yaw_deg = math.degrees(math.atan2(dx, dy)) % 360.0 if (dx or dy) else 0.0
                await self._drone.action.goto_location(
                    target_lat,
                    target_lon,
                    self._home_abs_alt + float(altitude_m),
                    yaw_deg,
                )
                await self._wait_for_position(float(x), float(y), float(altitude_m))

            updated = await self._read_state()
            return {
                "approved": True,
                "reason_code": "APPROVED",
                "message": f"Waypoint ({x:.1f}, {y:.1f}, {altitude_m:.1f}m) raggiunto.",
                "telemetry": self._format_telemetry(updated),
            }

    async def return_to_home(self, safe_altitude_m: float = 6.0) -> dict[str, Any]:
        async with self._lock:
            state = await self._read_state()
            decision = self.safety.validate_trajectory(
                state.x, state.y, 0.0, 0.0, safe_altitude_m, state.battery_pct
            )
            if not decision.approved:
                return _rejected_response(decision)

            if self.sim_mode == "mock":
                horiz_dist = math.hypot(self._mock_state.x, self._mock_state.y)
                vert_dist = abs(safe_altitude_m - self._mock_state.altitude_m) + safe_altitude_m
                self._mock_state.x = 0.0
                self._mock_state.y = 0.0
                self._mock_state.altitude_m = 0.0
                self._mock_state.is_armed = False
                self._consume_mock_battery(horiz_dist + vert_dist, base_cost=0.5)
            else:
                assert (
                    self._home_lat is not None
                    and self._home_lon is not None
                    and self._home_abs_alt is not None
                )
                if state.is_armed or state.altitude_m > 0.5:
                    await self._drone.action.goto_location(
                        self._home_lat,
                        self._home_lon,
                        self._home_abs_alt + float(safe_altitude_m),
                        0.0,
                    )
                    await self._wait_for_position(0.0, 0.0, float(safe_altitude_m))
                    await self._drone.action.land()
                    await self._wait_for_landed()

            updated = await self._read_state()
            return {
                "approved": True,
                "reason_code": "APPROVED",
                "message": (
                    f"Ritorno alla Home (0.0, 0.0) a quota sicura {safe_altitude_m:.1f}m "
                    "e atterraggio completati."
                ),
                "telemetry": self._format_telemetry(updated),
            }


mcp = FastMCP("drone-mission-control")
_controller: DroneMissionController | None = None


def get_controller() -> DroneMissionController:
    """Restituisce il controller attivo, riallineandolo se SIM_MODE cambia."""
    global _controller
    desired_mode = _resolve_sim_mode()
    if _controller is None or _controller.sim_mode != desired_mode:
        _controller = DroneMissionController(sim_mode=desired_mode)
    return _controller


def reset_controller(
    sim_mode: str | None = None,
    safety: SafetyController | None = None,
    system_address: str = DEFAULT_SYSTEM_ADDRESS,
) -> DroneMissionController:
    """Reinizializza il controller globale (utile per test e reset missione)."""
    global _controller
    _controller = DroneMissionController(
        sim_mode=sim_mode,
        safety=safety,
        system_address=system_address,
    )
    return _controller


@mcp.tool()
def get_site_map() -> dict[str, Any]:
    """Restituisce la mappa statica del sito industriale: limiti geofence, No-Fly Zone ed edifici.

    Include coordinate, dimensioni, altezze degli edifici (building_A, building_B, building_C),
    raggio della No-Fly Zone e margine di sicurezza applicato dal SafetyController.
    """
    return get_controller().get_site_map()


@mcp.tool()
async def get_telemetry() -> dict[str, Any]:
    """Restituisce la telemetria corrente del drone nel frame locale ENU.

    Campi restituiti: x (Est, m), y (Nord, m), altitude_m (quota relativa, m),
    battery_pct (0-100%), is_armed (bool) e sim_mode ('mock' o 'live').
    """
    return await get_controller().get_telemetry()


@mcp.tool()
async def arm_and_takeoff(altitude_m: float) -> dict[str, Any]:
    """Valida la quota richiesta tramite SafetyController, arma il drone e decolla.

    Args:
        altitude_m: Quota target di decollo in metri (deve rispettare [MIN_ALTITUDE_M, MAX_ALTITUDE_M]).
    """
    return await get_controller().arm_and_takeoff(altitude_m)


@mcp.tool()
async def goto_waypoint(x: float, y: float, altitude_m: float) -> dict[str, Any]:
    """Muove il drone verso il waypoint ENU (x, y, altitude_m) dopo validazione pre-esecuzione.

    Verifica sia il punto target che l'intera traiettoria rettilinea dalla posizione corrente
    tramite SafetyController. Se la verifica fallisce, non invia alcun comando a MAVSDK e
    restituisce {"approved": False, "reason_code": ..., "message": ...} per la ripianificazione.

    Args:
        x: Coordinata Est locale in metri rispetto alla Home.
        y: Coordinata Nord locale in metri rispetto alla Home.
        altitude_m: Quota target in metri rispetto alla Home.
    """
    return await get_controller().goto_waypoint(x, y, altitude_m)


@mcp.tool()
async def return_to_home(safe_altitude_m: float = 6.0) -> dict[str, Any]:
    """Riporta il drone alla Home (0, 0) a una quota sicura validata e completa l'atterraggio.

    Evita l'RTL di default a 60m verificando la traiettoria di rientro verso (0, 0)
    a `safe_altitude_m` tramite SafetyController prima di eseguire navigazione e atterraggio.

    Args:
        safe_altitude_m: Quota sicura di rientro in metri (default 6.0m).
    """
    return await get_controller().return_to_home(safe_altitude_m)


if __name__ == "__main__":
    mcp.run()
