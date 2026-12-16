from __future__ import annotations

import asyncio
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from fastmcp import FastMCP

from src.safety.controller import SafetyController, SafetyDecision

load_dotenv()

DEFAULT_SYSTEM_ADDRESS = "udpin://0.0.0.0:14540"
VALID_SIM_MODES = {"mock", "live"}
TERMINAL_STATUSES = {"completed", "paused", "failed", "aborted", "rejected"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_operation_id() -> str:
    return f"op-{uuid.uuid4().hex[:12]}"


def _make_error(
    code: str, message: str, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "code": code,
        "message": message,
        "details": details or {},
    }


async def _anext_with_timeout(stream: Any, timeout_s: float) -> Any:
    iterator = aiter(stream)
    try:
        return await asyncio.wait_for(anext(iterator), timeout=timeout_s)
    except StopAsyncIteration as exc:
        raise TimeoutError("Stream di telemetria MAVSDK terminato senza dati.") from exc
    finally:
        aclose = getattr(iterator, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass


@dataclass
class DroneState:
    """Stato fisico locale del drone (frame ENU rispetto alla Home)."""

    x: float = 0.0
    y: float = 0.0
    altitude_m: float = 0.0
    is_armed: bool = False
    battery_pct: float = 100.0
    timestamp_utc: str = field(default_factory=_utc_now_iso)
    monotonic_ts: float = field(default_factory=time.monotonic)


@dataclass
class OperationEvent:
    """Evento discreto del ciclo di vita di un'operazione."""

    event: str
    timestamp_utc: str
    detail: str
    telemetry: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "event": self.event,
            "timestamp_utc": self.timestamp_utc,
            "detail": self.detail,
        }
        if self.telemetry is not None:
            payload["telemetry"] = self.telemetry
        return payload


@dataclass
class OperationRecord:
    """Stato asincrono e tracciabilità di un comando/missione."""

    operation_id: str
    command: str
    status: str
    reason_code: str
    message: str
    target: dict[str, Any] = field(default_factory=dict)
    progress_pct: float = 0.0
    distance_to_target_m: float | None = None
    errors: list[dict[str, Any]] = field(default_factory=list)
    events: list[OperationEvent] = field(default_factory=list)
    created_at_utc: str = field(default_factory=_utc_now_iso)
    updated_at_utc: str = field(default_factory=_utc_now_iso)
    completed_at_utc: str | None = None
    initiated_by: str = "client"

    def add_event(
        self,
        event: str,
        detail: str,
        telemetry: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now_iso()
        self.updated_at_utc = now
        self.events.append(
            OperationEvent(
                event=event,
                timestamp_utc=now,
                detail=detail,
                telemetry=telemetry,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "command": self.command,
            "status": self.status,
            "reason_code": self.reason_code,
            "message": self.message,
            "target": dict(self.target),
            "progress_pct": round(self.progress_pct, 2),
            "distance_to_target_m": (
                round(self.distance_to_target_m, 3)
                if self.distance_to_target_m is not None
                else None
            ),
            "errors": list(self.errors),
            "events": [e.to_dict() for e in self.events],
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "initiated_by": self.initiated_by,
        }


def _resolve_sim_mode(sim_mode: str | None = None) -> str:
    mode = (
        (sim_mode if sim_mode is not None else os.getenv("SIM_MODE", "mock"))
        .strip()
        .lower()
    )
    if mode not in VALID_SIM_MODES:
        raise ValueError(
            f"SIM_MODE non valido: '{mode}'. Valori supportati: {sorted(VALID_SIM_MODES)}."
        )
    return mode


def _resolve_system_address(system_address: str | None = None) -> str:
    raw = (
        system_address
        if system_address is not None
        else os.getenv("PX4_CONNECTION_URL", DEFAULT_SYSTEM_ADDRESS)
    ).strip()
    if raw.startswith("udp://:"):
        return "udpin://0.0.0.0:" + raw.split("udp://:", 1)[1]
    return raw or DEFAULT_SYSTEM_ADDRESS


class DroneMissionController:
    """Gestore dual-mode (mock | live) asincrono protetto da SafetyController e failsafe deterministico."""

    def __init__(
        self,
        sim_mode: str | None = None,
        safety: SafetyController | None = None,
        system_address: str | None = None,
        mock_step_delay_s: float = 0.02,
        mock_speed_mps: float = 10.0,
        takeoff_timeout_s: float = 25.0,
        goto_timeout_s: float = 35.0,
        land_timeout_s: float = 30.0,
        telemetry_timeout_s: float = 2.0,
        max_telemetry_age_s: float | None = None,
        failsafe_poll_interval_s: float | None = None,
        enable_failsafe_monitor: bool = True,
    ) -> None:
        self.sim_mode = _resolve_sim_mode(sim_mode)
        if safety is not None:
            self.safety = safety
            if max_telemetry_age_s is not None:
                self.safety.max_telemetry_age_s = max_telemetry_age_s
        else:
            self.safety = SafetyController(max_telemetry_age_s=max_telemetry_age_s)
        self.system_address = _resolve_system_address(system_address)
        self.mock_step_delay_s = mock_step_delay_s
        self.mock_speed_mps = mock_speed_mps
        self.takeoff_timeout_s = takeoff_timeout_s
        self.goto_timeout_s = goto_timeout_s
        self.land_timeout_s = land_timeout_s
        self.telemetry_timeout_s = telemetry_timeout_s
        self.max_telemetry_age_s = self.safety.max_telemetry_age_s
        self.failsafe_poll_interval_s = (
            failsafe_poll_interval_s
            if failsafe_poll_interval_s is not None
            else (0.5 if self.sim_mode == "live" else 0.1)
        )
        self.enable_failsafe_monitor = enable_failsafe_monitor

        self._state_lock = asyncio.Lock()
        self._connect_lock = asyncio.Lock()
        self._failsafe_eval_lock = asyncio.Lock()

        # Stato simulato per modalità mock
        self._mock_state = DroneState()
        self._mock_telemetry_age_override_s: float | None = None

        # Stato connessione per modalità live (MAVSDK)
        self._drone: Any = None
        self._connected: bool = False
        self._home_lat: float | None = None
        self._home_lon: float | None = None
        self._home_abs_alt: float | None = None
        self._last_live_battery_pct: float = 100.0
        self._last_live_armed: bool = False

        # Tracciamento operazioni asincrone
        self._operations: dict[str, OperationRecord] = {}
        self._operation_done_events: dict[str, asyncio.Event] = {}
        self._active_operation_id: str | None = None
        self._last_operation_id: str | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._cancel_reason: str | None = None
        self._is_paused: bool = False

        # Monitor failsafe deterministico
        self._failsafe_active: bool = False
        self._failsafe_reason: str | None = None
        self._failsafe_action: str | None = None
        self._failsafe_operation_id: str | None = None
        self._failsafe_history: list[dict[str, Any]] = []
        self._failsafe_task: asyncio.Task[None] | None = None
        self._shutdown_requested: bool = False

    def _build_response(
        self,
        *,
        status: str,
        operation_id: str,
        command: str,
        approved: bool,
        reason_code: str,
        message: str,
        errors: list[dict[str, Any]] | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "status": status,
            "operation_id": operation_id,
            "command": command,
            "approved": approved,
            "reason_code": reason_code,
            "message": message,
            "errors": list(errors) if errors else [],
            "evidence": {
                "timestamp_utc": _utc_now_iso(),
                "sim_mode": self.sim_mode,
                **(evidence or {}),
            },
        }

    def _site_map_payload(self) -> dict[str, Any]:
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

    def get_site_map(self) -> dict[str, Any]:
        """Restituisce la mappa del sito industriale sincronizzata con SafetyController."""
        op_id = _new_operation_id()
        site_map = self._site_map_payload()
        return self._build_response(
            status="ok",
            operation_id=op_id,
            command="get_site_map",
            approved=True,
            reason_code="OK",
            message="Mappa del sito industriale recuperata.",
            evidence={"site_map": site_map},
        )

    def _ensure_failsafe_monitor(self) -> None:
        if self._shutdown_requested or not self.enable_failsafe_monitor:
            return
        if self._failsafe_task is not None and not self._failsafe_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._failsafe_task = loop.create_task(
            self._failsafe_loop(), name="drone-failsafe-monitor"
        )

    def _request_stop_background(self) -> None:
        self._shutdown_requested = True
        if self._failsafe_task is not None and not self._failsafe_task.done():
            self._failsafe_task.cancel()
        if self._active_task is not None and not self._active_task.done():
            self._cancel_reason = "aborted"
            self._active_task.cancel()

    async def shutdown(self) -> None:
        """Arresta in modo pulito il monitor failsafe e le eventuali operazioni attive."""
        self._shutdown_requested = True
        if self._failsafe_task is not None:
            if not self._failsafe_task.done():
                self._failsafe_task.cancel()
            try:
                await self._failsafe_task
            except asyncio.CancelledError:
                pass
            self._failsafe_task = None

        if self._active_task is not None:
            if not self._active_task.done():
                self._cancel_reason = "aborted"
                self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
            self._active_task = None

        if self._drone is not None:
            stop_fn = getattr(self._drone, "_stop_mavsdk_server", None)
            if callable(stop_fn):
                try:
                    stop_fn()
                except Exception:
                    pass
            self._drone = None
            self._connected = False

    async def _ensure_live_connected(self) -> None:
        if self._connected and self._drone is not None:
            return

        async with self._connect_lock:
            if self._connected and self._drone is not None:
                return

            from mavsdk import System

            drone = System()
            try:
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
            except Exception:
                stop_fn = getattr(drone, "_stop_mavsdk_server", None)
                if callable(stop_fn):
                    try:
                        stop_fn()
                    except Exception:
                        pass
                raise

    async def _read_state(self) -> DroneState:
        if self.sim_mode == "mock":
            now_mono = time.monotonic()
            if self._mock_telemetry_age_override_s is not None:
                age = max(0.0, self._mock_telemetry_age_override_s)
                ts_mono = now_mono - age
                ts_utc = datetime.fromtimestamp(
                    time.time() - age, tz=timezone.utc
                ).isoformat()
            else:
                ts_mono = now_mono
                ts_utc = _utc_now_iso()
                self._mock_state.monotonic_ts = ts_mono
                self._mock_state.timestamp_utc = ts_utc

            return DroneState(
                x=self._mock_state.x,
                y=self._mock_state.y,
                altitude_m=self._mock_state.altitude_m,
                is_armed=self._mock_state.is_armed,
                battery_pct=self._mock_state.battery_pct,
                timestamp_utc=ts_utc,
                monotonic_ts=ts_mono,
            )

        await self._ensure_live_connected()
        assert self._home_lat is not None and self._home_lon is not None

        pos = await _anext_with_timeout(
            self._drone.telemetry.position(), self.telemetry_timeout_s
        )
        sub_timeout = min(self.telemetry_timeout_s, 1.0)
        battery_pct = self._last_live_battery_pct
        try:
            batt = await _anext_with_timeout(
                self._drone.telemetry.battery(), sub_timeout
            )
            if batt is not None and not math.isnan(float(batt.remaining_percent)):
                battery_pct = float(batt.remaining_percent)
                self._last_live_battery_pct = battery_pct
        except TimeoutError:
            pass

        is_armed = self._last_live_armed
        try:
            armed_val = await _anext_with_timeout(
                self._drone.telemetry.armed(), sub_timeout
            )
            is_armed = bool(armed_val)
            self._last_live_armed = is_armed
        except TimeoutError:
            pass

        x, y = SafetyController.gps_to_local_xy(
            float(pos.latitude_deg),
            float(pos.longitude_deg),
            self._home_lat,
            self._home_lon,
        )

        return DroneState(
            x=x,
            y=y,
            altitude_m=float(pos.relative_altitude_m),
            is_armed=is_armed,
            battery_pct=battery_pct,
            timestamp_utc=_utc_now_iso(),
            monotonic_ts=time.monotonic(),
        )

    def _telemetry_age_s(self, state: DroneState) -> float:
        return max(0.0, time.monotonic() - state.monotonic_ts)

    def _format_telemetry(self, state: DroneState) -> dict[str, Any]:
        age_s = self._telemetry_age_s(state)
        return {
            "x": round(state.x, 3),
            "y": round(state.y, 3),
            "altitude_m": round(state.altitude_m, 3),
            "battery_pct": round(state.battery_pct, 2),
            "is_armed": state.is_armed,
            "sim_mode": self.sim_mode,
            "timestamp_utc": state.timestamp_utc,
            "telemetry_age_s": round(age_s, 3),
            "is_fresh": age_s <= self.max_telemetry_age_s,
        }

    def _consume_mock_battery(self, distance_m: float, base_cost: float = 0.5) -> None:
        drain = base_cost + distance_m * 0.15
        self._mock_state.battery_pct = max(0.0, self._mock_state.battery_pct - drain)

    async def _wait_for_altitude(
        self, target_alt_m: float, op: OperationRecord, timeout_s: float
    ) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        start_alt: float | None = None

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timeout ({timeout_s:.1f}s) nel raggiungimento della quota {target_alt_m:.1f}m."
                )

            try:
                async for pos in self._drone.telemetry.position():
                    cur_alt = float(pos.relative_altitude_m)
                    if start_alt is None:
                        start_alt = cur_alt
                    err = abs(target_alt_m - cur_alt)
                    total = abs(target_alt_m - start_alt)
                    op.distance_to_target_m = err
                    if total > 1e-3:
                        op.progress_pct = min(99.0, max(0.0, (1.0 - err / total) * 100.0))
                    op.updated_at_utc = _utc_now_iso()

                    if err <= 0.6:
                        return
                    if loop.time() >= deadline:
                        raise TimeoutError(
                            f"Timeout ({timeout_s:.1f}s) nel raggiungimento della quota {target_alt_m:.1f}m "
                            f"(residuo {err:.2f}m)."
                        )
            except TimeoutError:
                raise
            if loop.time() >= deadline:
                raise TimeoutError(
                    f"Timeout ({timeout_s:.1f}s) nel raggiungimento della quota {target_alt_m:.1f}m."
                )
            await asyncio.sleep(min(0.05, max(0.005, deadline - loop.time())))

    async def _wait_for_position(
        self,
        target_x: float,
        target_y: float,
        target_alt_m: float,
        op: OperationRecord,
        timeout_s: float,
    ) -> None:
        assert self._home_lat is not None and self._home_lon is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        initial_dist: float | None = None

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timeout ({timeout_s:.1f}s) verso waypoint ({target_x:.1f}, {target_y:.1f}, {target_alt_m:.1f}m)."
                )

            async for pos in self._drone.telemetry.position():
                cur_x, cur_y = SafetyController.gps_to_local_xy(
                    float(pos.latitude_deg),
                    float(pos.longitude_deg),
                    self._home_lat,
                    self._home_lon,
                )
                cur_alt = float(pos.relative_altitude_m)
                horiz_err = math.hypot(target_x - cur_x, target_y - cur_y)
                vert_err = abs(target_alt_m - cur_alt)
                dist_3d = math.hypot(horiz_err, vert_err)
                if initial_dist is None:
                    initial_dist = dist_3d
                op.distance_to_target_m = dist_3d
                if initial_dist > 1e-3:
                    op.progress_pct = min(99.0, max(0.0, (1.0 - dist_3d / initial_dist) * 100.0))
                op.updated_at_utc = _utc_now_iso()

                if horiz_err <= 0.8 and vert_err <= 0.6:
                    return
                if loop.time() >= deadline:
                    raise TimeoutError(
                        f"Timeout ({timeout_s:.1f}s) verso waypoint ({target_x:.1f}, {target_y:.1f}, {target_alt_m:.1f}m) "
                        f"(errore orizz={horiz_err:.2f}m, vert={vert_err:.2f}m)."
                    )

            if loop.time() >= deadline:
                raise TimeoutError(
                    f"Timeout ({timeout_s:.1f}s) verso waypoint ({target_x:.1f}, {target_y:.1f}, {target_alt_m:.1f}m)."
                )
            await asyncio.sleep(min(0.05, max(0.005, deadline - loop.time())))

    async def _wait_for_landed(self, op: OperationRecord, timeout_s: float) -> None:
        from mavsdk.telemetry import LandedState

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(f"Timeout ({timeout_s:.1f}s) durante l'atterraggio.")

            async for landed_state in self._drone.telemetry.landed_state():
                if landed_state == LandedState.ON_GROUND:
                    return
                if loop.time() >= deadline:
                    raise TimeoutError(
                        f"Timeout ({timeout_s:.1f}s) durante l'atterraggio."
                    )

            if loop.time() >= deadline:
                raise TimeoutError(f"Timeout ({timeout_s:.1f}s) durante l'atterraggio.")
            await asyncio.sleep(min(0.05, max(0.005, deadline - loop.time())))

    async def _run_mock_segment(
        self,
        *,
        target_x: float,
        target_y: float,
        target_alt: float,
        op: OperationRecord,
        base_battery_cost: float = 0.2,
        disarm_at_end: bool = False,
        progress_start: float = 0.0,
        progress_end: float = 100.0,
    ) -> None:
        start_x = self._mock_state.x
        start_y = self._mock_state.y
        start_alt = self._mock_state.altitude_m
        dx = target_x - start_x
        dy = target_y - start_y
        dz = target_alt - start_alt
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        step_dist = max(self.mock_speed_mps * max(self.mock_step_delay_s, 0.001), 0.25)
        num_steps = max(2, min(20, math.ceil(max(dist, 0.5) / step_dist)))

        if dist > 0:
            self._consume_mock_battery(0.0, base_cost=base_battery_cost)

        per_step_dist = dist / num_steps
        for step in range(1, num_steps + 1):
            await asyncio.sleep(self.mock_step_delay_s)
            frac = step / num_steps
            self._mock_state.x = start_x + dx * frac
            self._mock_state.y = start_y + dy * frac
            self._mock_state.altitude_m = start_alt + dz * frac
            self._mock_state.monotonic_ts = time.monotonic()
            self._mock_state.timestamp_utc = _utc_now_iso()
            if per_step_dist > 0:
                self._consume_mock_battery(per_step_dist, base_cost=0.0)

            rem = math.sqrt(
                (target_x - self._mock_state.x) ** 2
                + (target_y - self._mock_state.y) ** 2
                + (target_alt - self._mock_state.altitude_m) ** 2
            )
            op.distance_to_target_m = rem
            op.progress_pct = progress_start + (progress_end - progress_start) * frac
            op.updated_at_utc = _utc_now_iso()

        if disarm_at_end:
            self._mock_state.is_armed = False
            self._mock_state.altitude_m = 0.0

    async def _execute_operation(self, op: OperationRecord, runner: Any) -> None:
        done_event = self._operation_done_events[op.operation_id]
        try:
            op.status = "in_progress"
            op.reason_code = "ACTION_IN_PROGRESS"
            op.message = f"Esecuzione comando '{op.command}' avviata."
            op.add_event("action_started", op.message)

            await runner(op)

            final_state = await self._read_state()
            final_tel = self._format_telemetry(final_state)
            op.status = "completed"
            op.reason_code = "ACTION_COMPLETED"
            op.progress_pct = 100.0
            op.distance_to_target_m = 0.0
            op.completed_at_utc = _utc_now_iso()
            op.message = f"Azione '{op.command}' completata con successo."
            op.add_event("action_completed", op.message, telemetry=final_tel)
        except asyncio.CancelledError:
            cancel_reason = self._cancel_reason or "aborted"
            try:
                snap_tel = self._format_telemetry(await self._read_state())
            except Exception:
                snap_tel = None

            op.completed_at_utc = _utc_now_iso()
            if cancel_reason == "paused":
                op.status = "paused"
                op.reason_code = "ACTION_PAUSED"
                op.message = f"Azione '{op.command}' messa in pausa in hover."
                op.add_event("action_paused", op.message, telemetry=snap_tel)
            else:
                op.status = "aborted"
                op.reason_code = "ACTION_ABORTED"
                op.message = f"Azione '{op.command}' interrotta."
                op.add_event("action_aborted", op.message, telemetry=snap_tel)
            raise
        except TimeoutError as exc:
            try:
                snap_tel = self._format_telemetry(await self._read_state())
            except Exception:
                snap_tel = None
            op.status = "failed"
            op.reason_code = "OPERATION_TIMEOUT"
            op.message = str(exc)
            op.completed_at_utc = _utc_now_iso()
            op.errors.append(_make_error("OPERATION_TIMEOUT", str(exc), {"command": op.command}))
            op.add_event("action_failed", str(exc), telemetry=snap_tel)
        except Exception as exc:
            try:
                snap_tel = self._format_telemetry(await self._read_state())
            except Exception:
                snap_tel = None
            op.status = "failed"
            op.reason_code = "EXECUTION_ERROR"
            op.message = f"Errore durante '{op.command}': {exc}"
            op.completed_at_utc = _utc_now_iso()
            op.errors.append(_make_error("EXECUTION_ERROR", str(exc), {"command": op.command}))
            op.add_event("action_failed", op.message, telemetry=snap_tel)
        finally:
            if self._active_operation_id == op.operation_id:
                self._active_operation_id = None
                self._active_task = None
            if self._failsafe_operation_id == op.operation_id:
                self._failsafe_operation_id = None
            done_event.set()

    def _create_rejected_record(
        self,
        command: str,
        reason_code: str,
        message: str,
        target: dict[str, Any] | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> OperationRecord:
        op = OperationRecord(
            operation_id=_new_operation_id(),
            command=command,
            status="rejected",
            reason_code=reason_code,
            message=message,
            target=target or {},
            progress_pct=0.0,
            errors=[_make_error(reason_code, message, target or {})],
            completed_at_utc=_utc_now_iso(),
        )
        op.add_event("command_rejected", message, telemetry=telemetry)
        self._operations[op.operation_id] = op
        self._last_operation_id = op.operation_id
        ev = asyncio.Event()
        ev.set()
        self._operation_done_events[op.operation_id] = ev
        return op

    def _rejected_response(
        self,
        command: str,
        decision: SafetyDecision,
        target: dict[str, Any] | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        op = self._create_rejected_record(
            command=command,
            reason_code=decision.reason_code,
            message=decision.message,
            target=target,
            telemetry=telemetry,
        )
        return self._build_response(
            status="rejected",
            operation_id=op.operation_id,
            command=command,
            approved=False,
            reason_code=decision.reason_code,
            message=decision.message,
            errors=op.errors,
            evidence={
                "event": "command_rejected",
                "target": op.target,
                "telemetry": telemetry,
                "events": [e.to_dict() for e in op.events],
            },
        )

    async def _preempt_active_operation(self, reason: str = "aborted") -> OperationRecord | None:
        async with self._state_lock:
            task = self._active_task
            active_id = self._active_operation_id
            if task is None or task.done() or active_id is None:
                return None
            self._cancel_reason = reason
            task.cancel()
            op = self._operations.get(active_id)

        try:
            await task
        except asyncio.CancelledError:
            pass
        return op

    async def _dispatch_operation(
        self,
        *,
        command: str,
        target: dict[str, Any],
        message: str,
        telemetry: dict[str, Any],
        runner: Any,
        initiated_by: str = "client",
        preempt: bool = False,
    ) -> dict[str, Any]:
        if preempt:
            await self._preempt_active_operation(reason="aborted")

        async with self._state_lock:
            if self._active_task is not None and not self._active_task.done():
                active_op = self._operations.get(self._active_operation_id or "")
                err_msg = (
                    f"Operazione attiva '{self._active_operation_id}' "
                    f"({active_op.command if active_op else 'unknown'}) ancora in corso."
                )
                rej = self._create_rejected_record(
                    command=command,
                    reason_code="OPERATION_IN_PROGRESS",
                    message=err_msg,
                    target=target,
                    telemetry=telemetry,
                )
                return self._build_response(
                    status="rejected",
                    operation_id=rej.operation_id,
                    command=command,
                    approved=False,
                    reason_code="OPERATION_IN_PROGRESS",
                    message=err_msg,
                    errors=rej.errors,
                    evidence={
                        "event": "command_rejected",
                        "active_operation_id": self._active_operation_id,
                        "telemetry": telemetry,
                        "events": [e.to_dict() for e in rej.events],
                    },
                )

            op = OperationRecord(
                operation_id=_new_operation_id(),
                command=command,
                status="accepted",
                reason_code="COMMAND_ACCEPTED",
                message=message,
                target=target,
                progress_pct=0.0,
                initiated_by=initiated_by,
            )
            op.add_event("command_accepted", message, telemetry=telemetry)
            self._operations[op.operation_id] = op
            self._operation_done_events[op.operation_id] = asyncio.Event()
            self._active_operation_id = op.operation_id
            self._last_operation_id = op.operation_id
            self._cancel_reason = None
            if command != "pause_mission":
                self._is_paused = False
            if initiated_by == "failsafe":
                self._failsafe_operation_id = op.operation_id

            self._active_task = asyncio.create_task(
                self._execute_operation(op, runner),
                name=f"drone-op-{op.operation_id}",
            )

        return self._build_response(
            status="accepted",
            operation_id=op.operation_id,
            command=command,
            approved=True,
            reason_code="COMMAND_ACCEPTED",
            message=message,
            errors=[],
            evidence={
                "event": "command_accepted",
                "target": op.target,
                "initiated_by": initiated_by,
                "telemetry": telemetry,
                "events": [e.to_dict() for e in op.events],
            },
        )

    async def wait_for_operation(
        self, operation_id: str, timeout_s: float | None = None
    ) -> dict[str, Any]:
        """Attende il completamento di un'operazione (helper per test e script non agentici)."""
        ev = self._operation_done_events.get(operation_id)
        if ev is not None:
            if timeout_s is not None:
                await asyncio.wait_for(ev.wait(), timeout=timeout_s)
            else:
                await ev.wait()
        return await self.get_mission_progress(operation_id)

    def _failsafe_snapshot(self) -> dict[str, Any]:
        return {
            "active": self._failsafe_active,
            "reason_code": self._failsafe_reason,
            "action": self._failsafe_action,
            "operation_id": self._failsafe_operation_id,
            "history": list(self._failsafe_history),
        }

    async def check_failsafe_once(self) -> dict[str, Any] | None:
        """Valuta in modo deterministico lo stato del drone e attiva i failsafe senza attendere l'LLM."""
        if self.sim_mode == "live" and not self._connected:
            return None

        async with self._failsafe_eval_lock:
            # Se il failsafe ha completato l'atterraggio e il drone è al suolo disarmato, resetta il flag attivo
            if self._failsafe_active and self._failsafe_operation_id is None:
                try:
                    post_state = await self._read_state()
                    if not post_state.is_armed and post_state.altitude_m <= 0.3:
                        self._failsafe_active = False
                except Exception:
                    pass

            # Evita trigger multipli mentre una recovery failsafe è già in esecuzione
            if self._failsafe_operation_id is not None:
                return None

            state: DroneState | None = None
            read_error: str | None = None
            try:
                state = await self._read_state()
            except TimeoutError as exc:
                read_error = str(exc)
            except Exception as exc:
                read_error = str(exc)

            is_airborne_or_armed = False
            if state is not None:
                is_airborne_or_armed = state.is_armed or state.altitude_m > 0.3
            elif self._active_operation_id is not None or self._mock_state.is_armed:
                is_airborne_or_armed = True

            if not is_airborne_or_armed:
                return None

            if state is None:
                fs_eval = self.safety.evaluate_failsafe(
                    x=None,
                    y=None,
                    alt_m=None,
                    battery_pct=None,
                    telemetry_age_s=None,
                    is_armed=True,
                )
            else:
                fs_eval = self.safety.evaluate_failsafe(
                    x=state.x,
                    y=state.y,
                    alt_m=state.altitude_m,
                    battery_pct=state.battery_pct,
                    telemetry_age_s=self._telemetry_age_s(state),
                    is_armed=state.is_armed,
                )

            if not fs_eval.triggered:
                return None

            trigger_reason = fs_eval.reason_code
            trigger_action = fs_eval.action
            trigger_message = (
                f"{fs_eval.message} ({read_error})" if state is None and read_error else fs_eval.message
            )

            tel_snap = self._format_telemetry(state) if state is not None else None
            self._failsafe_active = True
            self._failsafe_reason = trigger_reason
            self._failsafe_action = trigger_action

            if trigger_action == "return_to_base":
                safe_alt = (
                    fs_eval.safe_altitude_m
                    if fs_eval.safe_altitude_m is not None
                    else self.safety.default_rtb_altitude_m
                )
                dispatch_res = await self._dispatch_return_to_base(
                    safe_altitude_m=safe_alt,
                    initiated_by="failsafe",
                    custom_message=trigger_message,
                    preempt=True,
                )
            else:
                dispatch_res = await self._dispatch_land(
                    initiated_by="failsafe",
                    custom_message=trigger_message,
                    preempt=True,
                )

            entry = {
                "timestamp_utc": _utc_now_iso(),
                "reason_code": trigger_reason,
                "action": trigger_action,
                "message": trigger_message,
                "operation_id": dispatch_res["operation_id"],
                "telemetry": tel_snap,
            }
            self._failsafe_history.append(entry)
            op = self._operations.get(dispatch_res["operation_id"])
            if op is not None:
                op.add_event("failsafe_triggered", trigger_message, telemetry=tel_snap)
            return entry

    async def _failsafe_loop(self) -> None:
        try:
            while not self._shutdown_requested:
                await self.check_failsafe_once()
                await asyncio.sleep(self.failsafe_poll_interval_s)
        except asyncio.CancelledError:
            return

    async def get_telemetry(self) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        op_id = _new_operation_id()
        try:
            state = await self._read_state()
        except TimeoutError as exc:
            return self._build_response(
                status="error",
                operation_id=op_id,
                command="get_telemetry",
                approved=False,
                reason_code="TELEMETRY_TIMEOUT",
                message=str(exc),
                errors=[_make_error("TELEMETRY_TIMEOUT", str(exc))],
                evidence={"telemetry": None},
            )

        tel = self._format_telemetry(state)
        if not tel["is_fresh"]:
            msg = (
                f"Telemetria non fresca (età {tel['telemetry_age_s']}s > "
                f"{self.max_telemetry_age_s}s)."
            )
            return self._build_response(
                status="stale",
                operation_id=op_id,
                command="get_telemetry",
                approved=False,
                reason_code="STALE_TELEMETRY",
                message=msg,
                errors=[_make_error("STALE_TELEMETRY", msg, {"telemetry_age_s": tel["telemetry_age_s"]})],
                evidence={"telemetry": tel},
            )

        return self._build_response(
            status="ok",
            operation_id=op_id,
            command="get_telemetry",
            approved=True,
            reason_code="OK",
            message="Telemetria corrente acquisita.",
            evidence={"telemetry": tel},
        )

    async def get_drone_status(self) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        op_id = _new_operation_id()
        try:
            state = await self._read_state()
            tel = self._format_telemetry(state)
        except TimeoutError as exc:
            return self._build_response(
                status="error",
                operation_id=op_id,
                command="get_drone_status",
                approved=False,
                reason_code="TELEMETRY_TIMEOUT",
                message=str(exc),
                errors=[_make_error("TELEMETRY_TIMEOUT", str(exc))],
                evidence={
                    "drone_status": {
                        "flight_mode": "unknown",
                        "is_armed": False,
                        "is_paused": self._is_paused,
                        "active_operation_id": self._active_operation_id,
                        "failsafe": self._failsafe_snapshot(),
                    },
                    "telemetry": None,
                },
            )

        if self._failsafe_active:
            flight_mode = "failsafe"
        elif self._active_operation_id is not None:
            flight_mode = "executing"
        elif self._is_paused and state.is_armed:
            flight_mode = "paused_hover"
        elif state.is_armed or state.altitude_m > 0.3:
            flight_mode = "hover"
        else:
            flight_mode = "landed_disarmed"

        active_op = (
            self._operations[self._active_operation_id].to_dict()
            if self._active_operation_id and self._active_operation_id in self._operations
            else None
        )

        return self._build_response(
            status="ok",
            operation_id=op_id,
            command="get_drone_status",
            approved=True,
            reason_code="OK",
            message=f"Stato drone: {flight_mode}.",
            evidence={
                "drone_status": {
                    "flight_mode": flight_mode,
                    "is_armed": state.is_armed,
                    "is_airborne": state.altitude_m > 0.3,
                    "is_paused": self._is_paused,
                    "connected": True if self.sim_mode == "mock" else self._connected,
                    "active_operation_id": self._active_operation_id,
                    "active_operation": active_op,
                    "last_operation_id": self._last_operation_id,
                    "failsafe": self._failsafe_snapshot(),
                },
                "telemetry": tel,
            },
        )

    async def takeoff(self, altitude_m: float) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        target = {"altitude_m": float(altitude_m)}
        if self._failsafe_active:
            return self._rejected_response(
                "takeoff",
                SafetyDecision(
                    False,
                    "FAILSAFE_ACTIVE",
                    f"Failsafe attivo ({self._failsafe_reason}): decollo rifiutato.",
                ),
                target=target,
            )

        try:
            state = await self._read_state()
        except TimeoutError as exc:
            return self._rejected_response(
                "takeoff",
                SafetyDecision(False, "TELEMETRY_TIMEOUT", str(exc)),
                target=target,
            )

        tel = self._format_telemetry(state)
        decision = self.safety.validate_waypoint(
            state.x,
            state.y,
            altitude_m,
            state.battery_pct,
            telemetry_age_s=self._telemetry_age_s(state),
        )
        if not decision.approved:
            return self._rejected_response(
                "takeoff", decision, target=target, telemetry=tel
            )

        async def _runner(op: OperationRecord) -> None:
            if self.sim_mode == "mock":
                self._mock_state.is_armed = True
                await self._run_mock_segment(
                    target_x=self._mock_state.x,
                    target_y=self._mock_state.y,
                    target_alt=float(altitude_m),
                    op=op,
                    base_battery_cost=1.0,
                )
            else:
                await self._drone.action.set_takeoff_altitude(float(altitude_m))
                if not state.is_armed:
                    await self._drone.action.arm()
                await self._drone.action.takeoff()
                await self._wait_for_altitude(
                    float(altitude_m), op, timeout_s=self.takeoff_timeout_s
                )

        return await self._dispatch_operation(
            command="takeoff",
            target=target,
            message=f"Comando takeoff a {altitude_m:.1f}m accettato.",
            telemetry=tel,
            runner=_runner,
        )

    async def goto_waypoint(
        self, x: float, y: float, altitude_m: float
    ) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        target = {"x": float(x), "y": float(y), "altitude_m": float(altitude_m)}
        if self._failsafe_active:
            return self._rejected_response(
                "goto_waypoint",
                SafetyDecision(
                    False,
                    "FAILSAFE_ACTIVE",
                    f"Failsafe attivo ({self._failsafe_reason}): navigazione rifiutata.",
                ),
                target=target,
            )

        try:
            state = await self._read_state()
        except TimeoutError as exc:
            return self._rejected_response(
                "goto_waypoint",
                SafetyDecision(False, "TELEMETRY_TIMEOUT", str(exc)),
                target=target,
            )

        tel = self._format_telemetry(state)
        decision = self.safety.validate_trajectory(
            state.x,
            state.y,
            x,
            y,
            altitude_m,
            state.battery_pct,
            start_alt_m=state.altitude_m,
            telemetry_age_s=self._telemetry_age_s(state),
        )
        if not decision.approved:
            return self._rejected_response(
                "goto_waypoint", decision, target=target, telemetry=tel
            )

        if not state.is_armed:
            return self._rejected_response(
                "goto_waypoint",
                SafetyDecision(
                    False,
                    "DRONE_NOT_ARMED",
                    "Il drone non è armato. Eseguire takeoff prima di navigare.",
                ),
                target=target,
                telemetry=tel,
            )

        async def _runner(op: OperationRecord) -> None:
            if self.sim_mode == "mock":
                await self._run_mock_segment(
                    target_x=float(x),
                    target_y=float(y),
                    target_alt=float(altitude_m),
                    op=op,
                    base_battery_cost=0.2,
                )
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
                await self._wait_for_position(
                    float(x), float(y), float(altitude_m), op, timeout_s=self.goto_timeout_s
                )

        return await self._dispatch_operation(
            command="goto_waypoint",
            target=target,
            message=f"Comando goto_waypoint ({x:.1f}, {y:.1f}, {altitude_m:.1f}m) accettato.",
            telemetry=tel,
            runner=_runner,
        )

    async def get_mission_progress(
        self, operation_id: str | None = None
    ) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        try:
            state = await self._read_state()
            tel: dict[str, Any] | None = self._format_telemetry(state)
        except TimeoutError:
            tel = None

        target_id = operation_id or self._active_operation_id or self._last_operation_id
        if target_id is None:
            return self._build_response(
                status="idle",
                operation_id=_new_operation_id(),
                command="get_mission_progress",
                approved=True,
                reason_code="NO_OPERATIONS",
                message="Nessuna operazione registrata.",
                evidence={"operation": None, "telemetry": tel},
            )

        op = self._operations.get(target_id)
        if op is None:
            msg = f"Operazione '{target_id}' non trovata."
            return self._build_response(
                status="not_found",
                operation_id=target_id,
                command="get_mission_progress",
                approved=False,
                reason_code="OPERATION_NOT_FOUND",
                message=msg,
                errors=[_make_error("OPERATION_NOT_FOUND", msg, {"operation_id": target_id})],
                evidence={"operation": None, "telemetry": tel},
            )

        op_dict = op.to_dict()
        return self._build_response(
            status=op.status,
            operation_id=op.operation_id,
            command="get_mission_progress",
            approved=op.status not in {"rejected", "failed"},
            reason_code=op.reason_code,
            message=op.message,
            errors=op.errors,
            evidence={
                "operation": op_dict,
                "progress_pct": op_dict["progress_pct"],
                "distance_to_target_m": op_dict["distance_to_target_m"],
                "events": op_dict["events"],
                "telemetry": tel,
            },
        )

    async def pause_mission(self, reason: str = "User requested pause") -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        paused_op = await self._preempt_active_operation(reason="paused")
        self._is_paused = True

        if self.sim_mode == "live" and self._connected and self._drone is not None:
            try:
                await self._drone.action.hold()
            except Exception as exc:
                return self._build_response(
                    status="error",
                    operation_id=paused_op.operation_id if paused_op else _new_operation_id(),
                    command="pause_mission",
                    approved=False,
                    reason_code="HOLD_FAILED",
                    message=f"Errore durante il comando hold MAVSDK: {exc}",
                    errors=[_make_error("HOLD_FAILED", str(exc))],
                    evidence={"reason": reason},
                )

        try:
            tel = self._format_telemetry(await self._read_state())
        except TimeoutError:
            tel = None

        if paused_op is not None:
            return self._build_response(
                status="paused",
                operation_id=paused_op.operation_id,
                command="pause_mission",
                approved=True,
                reason_code="MISSION_PAUSED",
                message=f"Operazione '{paused_op.operation_id}' messa in pausa ({reason}).",
                evidence={
                    "event": "action_paused",
                    "reason": reason,
                    "paused_operation": paused_op.to_dict(),
                    "telemetry": tel,
                },
            )

        return self._build_response(
            status="ok",
            operation_id=_new_operation_id(),
            command="pause_mission",
            approved=True,
            reason_code="NO_ACTIVE_OPERATION",
            message=f"Nessuna operazione attiva da mettere in pausa; stato hold confermato ({reason}).",
            evidence={"reason": reason, "telemetry": tel},
        )

    async def _dispatch_return_to_base(
        self,
        *,
        safe_altitude_m: float,
        initiated_by: str,
        custom_message: str | None = None,
        preempt: bool = True,
    ) -> dict[str, Any]:
        target = {"x": 0.0, "y": 0.0, "safe_altitude_m": float(safe_altitude_m)}
        try:
            state = await self._read_state()
        except TimeoutError as exc:
            return self._rejected_response(
                "return_to_base",
                SafetyDecision(False, "TELEMETRY_TIMEOUT", str(exc)),
                target=target,
            )

        tel = self._format_telemetry(state)
        if initiated_by == "client":
            decision = self.safety.validate_trajectory(
                state.x,
                state.y,
                0.0,
                0.0,
                safe_altitude_m,
                state.battery_pct,
                start_alt_m=state.altitude_m,
                telemetry_age_s=self._telemetry_age_s(state),
            )
            if not decision.approved:
                return self._rejected_response(
                    "return_to_base", decision, target=target, telemetry=tel
                )

        async def _runner(op: OperationRecord) -> None:
            if self.sim_mode == "mock":
                await self._run_mock_segment(
                    target_x=0.0,
                    target_y=0.0,
                    target_alt=float(safe_altitude_m),
                    op=op,
                    base_battery_cost=0.3,
                    disarm_at_end=False,
                    progress_start=0.0,
                    progress_end=70.0,
                )
                await self._run_mock_segment(
                    target_x=0.0,
                    target_y=0.0,
                    target_alt=0.0,
                    op=op,
                    base_battery_cost=0.2,
                    disarm_at_end=True,
                    progress_start=70.0,
                    progress_end=100.0,
                )
            else:
                assert (
                    self._home_lat is not None
                    and self._home_lon is not None
                    and self._home_abs_alt is not None
                )
                cur = await self._read_state()
                if cur.is_armed or cur.altitude_m > 0.3:
                    await self._drone.action.goto_location(
                        self._home_lat,
                        self._home_lon,
                        self._home_abs_alt + float(safe_altitude_m),
                        0.0,
                    )
                    await self._wait_for_position(
                        0.0, 0.0, float(safe_altitude_m), op, timeout_s=self.goto_timeout_s
                    )
                    await self._drone.action.land()
                    await self._wait_for_landed(op, timeout_s=self.land_timeout_s)

        msg = custom_message or (
            f"Comando return_to_base a quota sicura {safe_altitude_m:.1f}m accettato."
        )
        return await self._dispatch_operation(
            command="return_to_base",
            target=target,
            message=msg,
            telemetry=tel,
            runner=_runner,
            initiated_by=initiated_by,
            preempt=preempt,
        )

    async def return_to_base(self, safe_altitude_m: float = 6.0) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        return await self._dispatch_return_to_base(
            safe_altitude_m=safe_altitude_m,
            initiated_by="client",
            preempt=True,
        )

    async def _dispatch_land(
        self,
        *,
        initiated_by: str,
        custom_message: str | None = None,
        preempt: bool = True,
    ) -> dict[str, Any]:
        try:
            state = await self._read_state()
            tel = self._format_telemetry(state)
            target = {"x": round(state.x, 3), "y": round(state.y, 3), "altitude_m": 0.0}
        except TimeoutError:
            tel = {
                "x": None,
                "y": None,
                "altitude_m": None,
                "battery_pct": None,
                "is_armed": True,
                "sim_mode": self.sim_mode,
                "timestamp_utc": _utc_now_iso(),
                "telemetry_age_s": None,
                "is_fresh": False,
            }
            target = {"altitude_m": 0.0}

        async def _runner(op: OperationRecord) -> None:
            if self.sim_mode == "mock":
                await self._run_mock_segment(
                    target_x=self._mock_state.x,
                    target_y=self._mock_state.y,
                    target_alt=0.0,
                    op=op,
                    base_battery_cost=0.2,
                    disarm_at_end=True,
                )
            else:
                await self._drone.action.land()
                await self._wait_for_landed(op, timeout_s=self.land_timeout_s)

        msg = custom_message or "Comando land sul posto accettato."
        return await self._dispatch_operation(
            command="land",
            target=target,
            message=msg,
            telemetry=tel,
            runner=_runner,
            initiated_by=initiated_by,
            preempt=preempt,
        )

    async def land(self) -> dict[str, Any]:
        self._ensure_failsafe_monitor()
        return await self._dispatch_land(initiated_by="client", preempt=True)

    async def validate_mission_plan(
        self,
        waypoints: list[dict[str, Any]],
        takeoff_altitude_m: float | None = 6.0,
        return_altitude_m: float = 6.0,
    ) -> dict[str, Any]:
        """Valida un intero piano di missione prima di armare o muovere il drone."""
        self._ensure_failsafe_monitor()
        target = {
            "takeoff_altitude_m": takeoff_altitude_m,
            "waypoints": waypoints,
            "return_altitude_m": return_altitude_m,
        }
        if self._failsafe_active:
            return self._rejected_response(
                "validate_mission_plan",
                SafetyDecision(
                    False,
                    "FAILSAFE_ACTIVE",
                    f"Failsafe attivo ({self._failsafe_reason}): piano rifiutato.",
                ),
                target=target,
            )

        try:
            state = await self._read_state()
        except TimeoutError as exc:
            return self._rejected_response(
                "validate_mission_plan",
                SafetyDecision(False, "TELEMETRY_TIMEOUT", str(exc)),
                target=target,
            )

        tel = self._format_telemetry(state)
        effective_takeoff = takeoff_altitude_m
        if state.is_armed and state.altitude_m > 0.3:
            effective_takeoff = None
        elif effective_takeoff is None:
            return self._rejected_response(
                "validate_mission_plan",
                SafetyDecision(
                    False,
                    "TAKEOFF_REQUIRED",
                    "Il drone è a terra: specificare takeoff_altitude_m per validare il piano.",
                ),
                target=target,
                telemetry=tel,
            )

        parsed_waypoints: list[tuple[float, float, float]] = []
        for idx, wp in enumerate(waypoints, start=1):
            if not isinstance(wp, dict) or not {"x", "y", "altitude_m"}.issubset(wp.keys()):
                return self._rejected_response(
                    "validate_mission_plan",
                    SafetyDecision(
                        False,
                        "INVALID_COORDINATES",
                        f"Waypoint {idx} deve contenere le chiavi 'x', 'y', 'altitude_m'.",
                    ),
                    target=target,
                    telemetry=tel,
                )
            try:
                parsed_waypoints.append(
                    (float(wp["x"]), float(wp["y"]), float(wp["altitude_m"]))
                )
            except (TypeError, ValueError):
                return self._rejected_response(
                    "validate_mission_plan",
                    SafetyDecision(
                        False,
                        "INVALID_COORDINATES",
                        f"Waypoint {idx} contiene coordinate non numeriche.",
                    ),
                    target=target,
                    telemetry=tel,
                )

        decision = self.safety.validate_mission_plan(
            start_x=state.x,
            start_y=state.y,
            start_alt_m=state.altitude_m,
            battery_pct=state.battery_pct,
            waypoints=parsed_waypoints,
            takeoff_altitude_m=effective_takeoff,
            return_altitude_m=float(return_altitude_m),
            telemetry_age_s=self._telemetry_age_s(state),
        )

        evidence = {
            "failed_step_index": decision.failed_step_index,
            "failed_step_type": decision.failed_step_type,
            "estimated_total_distance_m": decision.estimated_total_distance_m,
            "estimated_remaining_battery_pct": decision.estimated_remaining_battery_pct,
            "telemetry": tel,
        }
        if not decision.approved:
            return self._build_response(
                status="rejected",
                operation_id=_new_operation_id(),
                command="validate_mission_plan",
                approved=False,
                reason_code=decision.reason_code,
                message=decision.message,
                errors=[
                    _make_error(
                        decision.reason_code,
                        decision.message,
                        {
                            "failed_step_index": decision.failed_step_index,
                            "failed_step_type": decision.failed_step_type,
                        },
                    )
                ],
                evidence=evidence,
            )

        return self._build_response(
            status="ok",
            operation_id=_new_operation_id(),
            command="validate_mission_plan",
            approved=True,
            reason_code=decision.reason_code,
            message=decision.message,
            evidence=evidence,
        )


mcp = FastMCP("drone-mission-control")
_controller: DroneMissionController | None = None


def get_controller() -> DroneMissionController:
    """Restituisce il controller attivo, riallineandolo se SIM_MODE cambia."""
    global _controller
    desired_mode = _resolve_sim_mode()
    if _controller is None or _controller.sim_mode != desired_mode:
        if _controller is not None:
            _controller._request_stop_background()
        _controller = DroneMissionController(sim_mode=desired_mode)
    return _controller


def reset_controller(
    sim_mode: str | None = None,
    safety: SafetyController | None = None,
    system_address: str | None = None,
    **kwargs: Any,
) -> DroneMissionController:
    """Reinizializza il controller globale (utile per test e reset missione)."""
    global _controller
    if _controller is not None:
        _controller._request_stop_background()
    _controller = DroneMissionController(
        sim_mode=sim_mode,
        safety=safety,
        system_address=system_address,
        **kwargs,
    )
    return _controller


@mcp.tool()
def get_site_map() -> dict[str, Any]:
    """Restituisce la mappa statica del sito industriale: geofence, No-Fly Zone ed edifici."""
    return get_controller().get_site_map()


@mcp.tool()
async def get_drone_status() -> dict[str, Any]:
    """Restituisce stato operativo aggregato del drone, operazione attiva e stato failsafe."""
    return await get_controller().get_drone_status()


@mcp.tool()
async def get_telemetry() -> dict[str, Any]:
    """Restituisce la telemetria corrente del drone nel frame locale ENU con freschezza e timestamp."""
    return await get_controller().get_telemetry()


@mcp.tool()
async def takeoff(altitude_m: float) -> dict[str, Any]:
    """Valida la quota richiesta tramite SafetyController, arma e avvia il decollo asincrono.

    Restituisce immediatamente `status='accepted'` (evento `command_accepted`) oppure
    `status='rejected'` se i controlli deterministici falliscono.

    Args:
        altitude_m: Quota target di decollo in metri (deve rispettare [MIN_ALTITUDE_M, MAX_ALTITUDE_M]).
    """
    return await get_controller().takeoff(altitude_m)


@mcp.tool()
async def goto_waypoint(x: float, y: float, altitude_m: float) -> dict[str, Any]:
    """Valida waypoint e traiettoria tramite SafetyController e avvia la navigazione asincrona.

    Restituisce immediatamente `status='accepted'` (evento `command_accepted`) oppure
    `status='rejected'` prima dell'invio a MAVSDK.

    Args:
        x: Coordinata Est locale in metri rispetto alla Home.
        y: Coordinata Nord locale in metri rispetto alla Home.
        altitude_m: Quota target in metri rispetto alla Home.
    """
    return await get_controller().goto_waypoint(x, y, altitude_m)


@mcp.tool()
async def get_mission_progress(operation_id: str | None = None) -> dict[str, Any]:
    """Restituisce avanzamento, stato corrente ed eventi discreti di un'operazione asincrona.

    Args:
        operation_id: ID operazione restituito da takeoff/goto_waypoint/return_to_base/land.
                      Se omesso, ispeziona l'operazione attiva o l'ultima eseguita.
    """
    return await get_controller().get_mission_progress(operation_id)


@mcp.tool()
async def pause_mission(reason: str = "User requested pause") -> dict[str, Any]:
    """Interrompe l'operazione attiva e mantiene il drone in hover sul posto (hold).

    Args:
        reason: Motivazione opzionale della pausa.
    """
    return await get_controller().pause_mission(reason)


@mcp.tool()
async def return_to_base(safe_altitude_m: float = 6.0) -> dict[str, Any]:
    """Valida la traiettoria di rientro verso Home (0, 0) a quota sicura e avvia rientro + atterraggio.

    Args:
        safe_altitude_m: Quota sicura di rientro in metri (default 6.0m).
    """
    return await get_controller().return_to_base(safe_altitude_m)


@mcp.tool()
async def land() -> dict[str, Any]:
    """Avvia l'atterraggio immediato sul posto (disponibile anche con batteria bassa o failsafe)."""
    return await get_controller().land()


@mcp.tool()
async def validate_mission_plan(
    waypoints: list[dict[str, float]],
    takeoff_altitude_m: float | None = 6.0,
    return_altitude_m: float = 6.0,
) -> dict[str, Any]:
    """Valida deterministicamente un intero piano di missione (decollo, waypoint, rientro e batteria) senza muovere il drone.

    Args:
        waypoints: Lista ordinata di dict {'x': float, 'y': float, 'altitude_m': float}.
        takeoff_altitude_m: Quota di decollo richiesta se il drone è a terra (default 6.0m).
        return_altitude_m: Quota sicura di rientro verso Home (0, 0) (default 6.0m).
    """
    return await get_controller().validate_mission_plan(
        waypoints=waypoints,
        takeoff_altitude_m=takeoff_altitude_m,
        return_altitude_m=return_altitude_m,
    )


if __name__ == "__main__":
    mcp.run()
