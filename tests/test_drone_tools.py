import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.mcp_server import drone_tools
from src.safety.controller import SafetyController


def _assert_envelope(res: dict) -> None:
    assert {"status", "operation_id", "errors", "evidence"}.issubset(res.keys())
    assert isinstance(res["operation_id"], str) and res["operation_id"] != ""
    assert isinstance(res["errors"], list)
    assert isinstance(res["evidence"], dict)
    assert "timestamp_utc" in res["evidence"]


@pytest.fixture(autouse=True)
def reset_mock_controller(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "mock")
    drone_tools.reset_controller(
        sim_mode="mock",
        mock_step_delay_s=0.005,
        failsafe_poll_interval_s=0.02,
    )
    yield
    drone_tools.reset_controller(sim_mode="mock")


class TestMockModeTools:
    def test_fastmcp_registers_all_required_tools(self):
        async def check():
            try:
                tools = await drone_tools.mcp.list_tools()
                names = {t.name for t in tools}
                required = {
                    "get_drone_status",
                    "get_telemetry",
                    "takeoff",
                    "goto_waypoint",
                    "get_mission_progress",
                    "pause_mission",
                    "return_to_base",
                    "land",
                }
                assert required.issubset(names)
                assert "get_site_map" in names
                assert "arm_and_takeoff" not in names
                assert "return_to_home" not in names

                res = await drone_tools.mcp.call_tool("get_site_map", {})
                assert res is not None
            finally:
                await drone_tools.get_controller().shutdown()

        asyncio.run(check())

    def test_get_site_map_matches_industrial_site(self):
        res = drone_tools.get_site_map()
        _assert_envelope(res)
        assert res["status"] == "ok"
        assert res["approved"] is True
        assert res["errors"] == []

        site_map = res["evidence"]["site_map"]
        assert site_map["geofence"]["min_x_m"] == -35.0
        assert site_map["geofence"]["max_x_m"] == 35.0
        assert site_map["geofence"]["min_y_m"] == -35.0
        assert site_map["geofence"]["max_y_m"] == 35.0

        assert len(site_map["no_fly_zones"]) == 1
        nfz = site_map["no_fly_zones"][0]
        assert nfz["center_x"] == 0.0
        assert nfz["center_y"] == 18.0
        assert nfz["radius_m"] == 6.0

        buildings = {b["name"]: b for b in site_map["buildings"]}
        assert set(buildings.keys()) == {"building_A", "building_B", "building_C"}
        assert buildings["building_A"]["height_m"] == 8.0
        assert buildings["building_B"]["height_m"] == 10.0
        assert buildings["building_C"]["height_m"] == 6.0

    def test_mock_mission_lifecycle_and_distinct_events(self):
        async def scenario():
            ctrl = drone_tools.get_controller()
            try:
                status0 = await drone_tools.get_drone_status()
                _assert_envelope(status0)
                assert status0["evidence"]["drone_status"]["flight_mode"] == "landed_disarmed"

                t0_res = await drone_tools.get_telemetry()
                _assert_envelope(t0_res)
                assert t0_res["status"] == "ok"
                t0 = t0_res["evidence"]["telemetry"]
                assert t0["x"] == 0.0
                assert t0["y"] == 0.0
                assert t0["altitude_m"] == 0.0
                assert t0["battery_pct"] == 100.0
                assert t0["is_armed"] is False
                assert t0["is_fresh"] is True

                # Takeoff: comando accettato vs azione completata
                takeoff_ack = await drone_tools.takeoff(6.0)
                _assert_envelope(takeoff_ack)
                assert takeoff_ack["status"] == "accepted"
                assert takeoff_ack["approved"] is True
                assert takeoff_ack["errors"] == []
                assert takeoff_ack["evidence"]["event"] == "command_accepted"

                takeoff_done = await ctrl.wait_for_operation(takeoff_ack["operation_id"])
                _assert_envelope(takeoff_done)
                assert takeoff_done["status"] == "completed"
                events = [e["event"] for e in takeoff_done["evidence"]["events"]]
                assert events == ["command_accepted", "action_started", "action_completed"]
                assert takeoff_done["evidence"]["telemetry"]["is_armed"] is True
                assert takeoff_done["evidence"]["telemetry"]["altitude_m"] == pytest.approx(6.0, abs=1e-3)
                assert takeoff_done["evidence"]["telemetry"]["battery_pct"] < 100.0

                # Waypoint
                wp_ack = await drone_tools.goto_waypoint(10.0, 0.0, 6.0)
                _assert_envelope(wp_ack)
                assert wp_ack["status"] == "accepted"
                assert wp_ack["evidence"]["event"] == "command_accepted"

                wp_done = await ctrl.wait_for_operation(wp_ack["operation_id"])
                assert wp_done["status"] == "completed"
                assert wp_done["evidence"]["telemetry"]["x"] == pytest.approx(10.0, abs=1e-3)
                assert wp_done["evidence"]["telemetry"]["y"] == pytest.approx(0.0, abs=1e-3)

                # Return to base
                rtb_ack = await drone_tools.return_to_base(safe_altitude_m=6.0)
                assert rtb_ack["status"] == "accepted"
                rtb_done = await ctrl.wait_for_operation(rtb_ack["operation_id"])
                assert rtb_done["status"] == "completed"
                assert rtb_done["evidence"]["telemetry"]["x"] == pytest.approx(0.0, abs=1e-3)
                assert rtb_done["evidence"]["telemetry"]["y"] == pytest.approx(0.0, abs=1e-3)
                assert rtb_done["evidence"]["telemetry"]["altitude_m"] == 0.0
                assert rtb_done["evidence"]["telemetry"]["is_armed"] is False

                # Takeoff + land standalone
                tk2 = await drone_tools.takeoff(5.0)
                await ctrl.wait_for_operation(tk2["operation_id"])
                land_ack = await drone_tools.land()
                assert land_ack["status"] == "accepted"
                land_done = await ctrl.wait_for_operation(land_ack["operation_id"])
                assert land_done["status"] == "completed"
                assert land_done["evidence"]["telemetry"]["altitude_m"] == 0.0
                assert land_done["evidence"]["telemetry"]["is_armed"] is False
            finally:
                await ctrl.shutdown()

        asyncio.run(scenario())

    def test_safety_barriers_block_unsafe_commands(self):
        async def scenario():
            ctrl = drone_tools.get_controller()
            try:
                # Decollo fuori quota consentita
                bad_takeoff = await drone_tools.takeoff(30.0)
                _assert_envelope(bad_takeoff)
                assert bad_takeoff["status"] == "rejected"
                assert bad_takeoff["approved"] is False
                assert bad_takeoff["reason_code"] == "ALTITUDE_OUT_OF_BOUNDS"
                assert bad_takeoff["errors"][0]["code"] == "ALTITUDE_OUT_OF_BOUNDS"
                assert (await drone_tools.get_telemetry())["evidence"]["telemetry"]["is_armed"] is False

                # Goto da disarmato bloccato
                not_armed = await drone_tools.goto_waypoint(5.0, 0.0, 5.0)
                assert not_armed["status"] == "rejected"
                assert not_armed["reason_code"] == "DRONE_NOT_ARMED"

                # Decollo valido
                tk = await drone_tools.takeoff(6.0)
                assert tk["status"] == "accepted"
                await ctrl.wait_for_operation(tk["operation_id"])

                # Waypoint fuori geofence bloccato
                gf_res = await drone_tools.goto_waypoint(40.0, 0.0, 6.0)
                assert gf_res["status"] == "rejected"
                assert gf_res["reason_code"] == "GEOFENCE_VIOLATION"

                # Goto dentro NFZ bloccato (stato non aggiornato)
                nfz_res = await drone_tools.goto_waypoint(0.0, 18.0, 6.0)
                assert nfz_res["status"] == "rejected"
                assert nfz_res["reason_code"] == "NO_FLY_ZONE_VIOLATION"
                t_after = (await drone_tools.get_telemetry())["evidence"]["telemetry"]
                assert (t_after["x"], t_after["y"]) == (0.0, 0.0)

                # Traiettoria verso (0, 30) che attraversa NFZ bloccata
                traj_res = await drone_tools.goto_waypoint(0.0, 30.0, 6.0)
                assert traj_res["status"] == "rejected"
                assert traj_res["reason_code"] == "NO_FLY_ZONE_VIOLATION"

                # Collisione edificio A bloccata
                bldg_res = await drone_tools.goto_waypoint(15.0, 15.0, 5.0)
                assert bldg_res["status"] == "rejected"
                assert bldg_res["reason_code"] == "OBSTACLE_COLLISION_RISK"

                # Return to base a quota 60m (default PX4) bloccato
                bad_rtb = await drone_tools.return_to_base(safe_altitude_m=60.0)
                assert bad_rtb["status"] == "rejected"
                assert bad_rtb["reason_code"] == "ALTITUDE_OUT_OF_BOUNDS"

                # Telemetria stantia blocca nuovi comandi
                ctrl._mock_telemetry_age_override_s = 5.0
                stale_res = await drone_tools.goto_waypoint(5.0, 0.0, 6.0)
                assert stale_res["status"] == "rejected"
                assert stale_res["reason_code"] == "STALE_TELEMETRY"
                ctrl._mock_telemetry_age_override_s = None
            finally:
                await ctrl.shutdown()

        asyncio.run(scenario())

    def test_pause_mission_cancels_active_navigation_mid_flight(self):
        async def scenario():
            ctrl = drone_tools.reset_controller(
                sim_mode="mock",
                mock_step_delay_s=0.02,
                mock_speed_mps=15.0,
                enable_failsafe_monitor=False,
            )
            try:
                tk = await drone_tools.takeoff(6.0)
                await ctrl.wait_for_operation(tk["operation_id"])

                wp_ack = await drone_tools.goto_waypoint(30.0, 0.0, 6.0)
                assert wp_ack["status"] == "accepted"
                op_id = wp_ack["operation_id"]

                # Attendi che la navigazione sia effettivamente avviata ma non conclusa
                await asyncio.sleep(0.08)
                mid_progress = await drone_tools.get_mission_progress(op_id)
                assert mid_progress["status"] == "in_progress"

                pause_res = await drone_tools.pause_mission("Ostacolo temporaneo")
                _assert_envelope(pause_res)
                assert pause_res["status"] == "paused"
                assert pause_res["operation_id"] == op_id
                assert pause_res["approved"] is True
                assert pause_res["evidence"]["event"] == "action_paused"

                final_prog = await drone_tools.get_mission_progress(op_id)
                assert final_prog["status"] == "paused"
                events = [e["event"] for e in final_prog["evidence"]["events"]]
                assert "command_accepted" in events
                assert "action_paused" in events
                assert "action_completed" not in events

                tel = (await drone_tools.get_telemetry())["evidence"]["telemetry"]
                assert 0.0 < tel["x"] < 30.0
                assert tel["is_armed"] is True

                # Atterraggio sul posto dopo pausa
                land_ack = await drone_tools.land()
                land_done = await ctrl.wait_for_operation(land_ack["operation_id"])
                assert land_done["status"] == "completed"
                assert land_done["evidence"]["telemetry"]["is_armed"] is False
            finally:
                await ctrl.shutdown()

        asyncio.run(scenario())

    def test_failsafe_monitor_triggers_deterministically_without_llm(self):
        async def scenario():
            # Caso 1: batteria sotto soglia (18%) con percorso libero -> return_to_base autonomo
            ctrl = drone_tools.reset_controller(
                sim_mode="mock",
                mock_step_delay_s=0.005,
                failsafe_poll_interval_s=0.02,
            )
            try:
                tk = await drone_tools.takeoff(6.0)
                await ctrl.wait_for_operation(tk["operation_id"])
                wp = await drone_tools.goto_waypoint(10.0, 0.0, 6.0)
                await ctrl.wait_for_operation(wp["operation_id"])

                ctrl._mock_state.battery_pct = 18.0
                fs_event = await ctrl.check_failsafe_once()
                assert fs_event is not None
                assert fs_event["reason_code"] == "LOW_BATTERY_FAILSAFE"
                assert fs_event["action"] == "return_to_base"

                fs_done = await ctrl.wait_for_operation(fs_event["operation_id"])
                assert fs_done["status"] == "completed"
                assert fs_done["evidence"]["telemetry"]["x"] == pytest.approx(0.0, abs=1e-3)
                assert fs_done["evidence"]["telemetry"]["is_armed"] is False

                status_after = await drone_tools.get_drone_status()
                assert len(status_after["evidence"]["drone_status"]["failsafe"]["history"]) >= 1
            finally:
                await ctrl.shutdown()

            # Caso 2: violazione geofence durante navigazione attiva -> abort + land
            ctrl2 = drone_tools.reset_controller(
                sim_mode="mock",
                mock_step_delay_s=0.02,
                failsafe_poll_interval_s=0.02,
                enable_failsafe_monitor=False,
            )
            try:
                tk2 = await drone_tools.takeoff(6.0)
                await ctrl2.wait_for_operation(tk2["operation_id"])
                nav = await drone_tools.goto_waypoint(25.0, 0.0, 6.0)
                await asyncio.sleep(0.04)
                ctrl2._mock_state.x = 38.0  # Deriva oltre geofence

                fs2 = await ctrl2.check_failsafe_once()
                assert fs2 is not None
                assert fs2["reason_code"] == "GEOFENCE_BREACH_FAILSAFE"
                assert fs2["action"] == "land"

                nav_after = await ctrl2.wait_for_operation(nav["operation_id"])
                assert nav_after["status"] == "aborted"

                land_done2 = await ctrl2.wait_for_operation(fs2["operation_id"])
                assert land_done2["status"] == "completed"
                assert land_done2["evidence"]["telemetry"]["is_armed"] is False
            finally:
                await ctrl2.shutdown()

            # Caso 3: telemetria stantia in volo -> land deterministico
            ctrl3 = drone_tools.reset_controller(
                sim_mode="mock",
                mock_step_delay_s=0.005,
                max_telemetry_age_s=1.0,
                enable_failsafe_monitor=False,
            )
            try:
                tk3 = await drone_tools.takeoff(6.0)
                await ctrl3.wait_for_operation(tk3["operation_id"])
                ctrl3._mock_telemetry_age_override_s = 3.0

                fs3 = await ctrl3.check_failsafe_once()
                assert fs3 is not None
                assert fs3["reason_code"] == "STALE_TELEMETRY"
                assert fs3["action"] == "land"

                ctrl3._mock_telemetry_age_override_s = None
                land_done3 = await ctrl3.wait_for_operation(fs3["operation_id"])
                assert land_done3["status"] == "completed"
            finally:
                await ctrl3.shutdown()

        asyncio.run(scenario())

    def test_validate_mission_plan_tool(self):
        async def scenario():
            try:
                good = await drone_tools.validate_mission_plan(
                    waypoints=[{"x": 10.0, "y": 0.0, "altitude_m": 6.0}],
                    takeoff_altitude_m=6.0,
                    return_altitude_m=6.0,
                )
                _assert_envelope(good)
                assert good["status"] == "ok"
                assert good["approved"] is True

                bad = await drone_tools.validate_mission_plan(
                    waypoints=[{"x": 0.0, "y": 30.0, "altitude_m": 6.0}],
                    takeoff_altitude_m=6.0,
                    return_altitude_m=6.0,
                )
                _assert_envelope(bad)
                assert bad["status"] == "rejected"
                assert bad["approved"] is False
                assert bad["reason_code"] == "NO_FLY_ZONE_VIOLATION"
                assert bad["evidence"]["failed_step_index"] == 1

                # Stato invariato (nessun movimento o armamento durante validate_mission_plan)
                tel = (await drone_tools.get_telemetry())["evidence"]["telemetry"]
                assert (tel["x"], tel["y"], tel["altitude_m"]) == (0.0, 0.0, 0.0)
                assert tel["is_armed"] is False
            finally:
                await drone_tools.get_controller().shutdown()

        asyncio.run(scenario())


class _FakeAsyncStream:
    def __init__(self, items):
        self._items = items

    def __aiter__(self):
        self._iter = iter(self._items)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class _FakeMavsdkSystem:
    def __init__(self):
        self.home_lat = 47.397971057728974
        self.home_lon = 8.546163739800146
        self.home_abs_alt = 488.0
        self.cur_lat = self.home_lat
        self.cur_lon = self.home_lon
        self.cur_rel_alt = 0.0
        self.is_armed = False
        self.battery_pct = 92.0
        self.landed_state_val = "ON_GROUND"
        self.simulate_stuck = False

        self.connected_addresses = []
        self.calls = []

        self.core = SimpleNamespace(connection_state=self._connection_state)
        self.telemetry = SimpleNamespace(
            health=self._health,
            home=self._home,
            position=self._position,
            battery=self._battery,
            armed=self._armed,
            landed_state=self._landed_state,
        )
        self.action = SimpleNamespace(
            set_takeoff_altitude=self._set_takeoff_altitude,
            arm=self._arm,
            takeoff=self._takeoff,
            goto_location=self._goto_location,
            land=self._land,
            hold=self._hold,
            return_to_launch=self._return_to_launch,
        )

    async def connect(self, system_address: str):
        self.connected_addresses.append(system_address)

    def _connection_state(self):
        return _FakeAsyncStream([SimpleNamespace(is_connected=True)])

    def _health(self):
        return _FakeAsyncStream(
            [
                SimpleNamespace(
                    is_global_position_ok=True,
                    is_home_position_ok=True,
                    is_armable=True,
                )
            ]
        )

    def _home(self):
        return _FakeAsyncStream(
            [
                SimpleNamespace(
                    latitude_deg=self.home_lat,
                    longitude_deg=self.home_lon,
                    absolute_altitude_m=self.home_abs_alt,
                    relative_altitude_m=0.0,
                )
            ]
        )

    def _position(self):
        return _FakeAsyncStream(
            [
                SimpleNamespace(
                    latitude_deg=self.cur_lat,
                    longitude_deg=self.cur_lon,
                    absolute_altitude_m=self.home_abs_alt + self.cur_rel_alt,
                    relative_altitude_m=self.cur_rel_alt,
                )
            ]
        )

    def _battery(self):
        return _FakeAsyncStream([SimpleNamespace(remaining_percent=self.battery_pct)])

    def _armed(self):
        return _FakeAsyncStream([self.is_armed])

    def _landed_state(self):
        return _FakeAsyncStream([self.landed_state_val])

    async def _set_takeoff_altitude(self, alt: float):
        self.calls.append(("set_takeoff_altitude", alt))
        self._target_takeoff_alt = alt

    async def _arm(self):
        self.calls.append(("arm",))
        self.is_armed = True

    async def _takeoff(self):
        self.calls.append(("takeoff",))
        if not self.simulate_stuck:
            self.cur_rel_alt = getattr(self, "_target_takeoff_alt", 5.0)
        self.landed_state_val = "IN_AIR"

    async def _goto_location(self, lat: float, lon: float, abs_alt: float, yaw: float):
        self.calls.append(("goto_location", lat, lon, abs_alt, yaw))
        if not self.simulate_stuck:
            self.cur_lat = lat
            self.cur_lon = lon
            self.cur_rel_alt = abs_alt - self.home_abs_alt

    async def _land(self):
        self.calls.append(("land",))
        self.cur_rel_alt = 0.0
        self.is_armed = False
        self.landed_state_val = "ON_GROUND"

    async def _hold(self):
        self.calls.append(("hold",))

    async def _return_to_launch(self):
        self.calls.append(("return_to_launch",))


class TestLiveModeWithMockedMavsdk:
    def test_live_mode_safety_enu_wgs84_pause_and_timeout(self, monkeypatch):
        fake_system = _FakeMavsdkSystem()

        fake_mavsdk = ModuleType("mavsdk")
        fake_mavsdk.System = lambda: fake_system
        fake_mavsdk_telemetry = ModuleType("mavsdk.telemetry")
        fake_mavsdk_telemetry.LandedState = SimpleNamespace(ON_GROUND="ON_GROUND")

        monkeypatch.setitem(sys.modules, "mavsdk", fake_mavsdk)
        monkeypatch.setitem(sys.modules, "mavsdk.telemetry", fake_mavsdk_telemetry)
        monkeypatch.setenv("SIM_MODE", "live")
        ctrl = drone_tools.reset_controller(
            sim_mode="live",
            goto_timeout_s=0.15,
            enable_failsafe_monitor=False,
        )

        async def scenario():
            try:
                t0_res = await drone_tools.get_telemetry()
                assert fake_system.connected_addresses == ["udpin://0.0.0.0:14540"]
                t0 = t0_res["evidence"]["telemetry"]
                assert t0["sim_mode"] == "live"
                assert t0["battery_pct"] == 92.0

                # Decollo valido (comando accettato -> azione completata)
                tk_ack = await drone_tools.takeoff(6.0)
                assert tk_ack["status"] == "accepted"
                tk_done = await ctrl.wait_for_operation(tk_ack["operation_id"])
                assert tk_done["status"] == "completed"
                assert tk_done["evidence"]["telemetry"]["altitude_m"] == pytest.approx(6.0, abs=1e-3)

                # Waypoint bloccato: nessun comando MAVSDK inviato
                calls_before = len(fake_system.calls)
                res_blocked = await drone_tools.goto_waypoint(15.0, 15.0, 5.0)
                assert res_blocked["status"] == "rejected"
                assert res_blocked["approved"] is False
                assert res_blocked["reason_code"] == "OBSTACLE_COLLISION_RISK"
                assert len(fake_system.calls) == calls_before

                # Waypoint valido: verifica conversione ENU -> WGS84
                wp_ack = await drone_tools.goto_waypoint(10.0, -5.0, 6.0)
                assert wp_ack["status"] == "accepted"
                wp_done = await ctrl.wait_for_operation(wp_ack["operation_id"])
                assert wp_done["status"] == "completed"
                assert wp_done["evidence"]["telemetry"]["x"] == pytest.approx(10.0, abs=1e-3)
                assert wp_done["evidence"]["telemetry"]["y"] == pytest.approx(-5.0, abs=1e-3)
                exp_lat, exp_lon = SafetyController.local_xy_to_gps(
                    10.0, -5.0, fake_system.home_lat, fake_system.home_lon
                )
                goto_call = [c for c in fake_system.calls if c[0] == "goto_location"][-1]
                assert goto_call[1] == pytest.approx(exp_lat, abs=1e-8)
                assert goto_call[2] == pytest.approx(exp_lon, abs=1e-8)

                # Pause invoca action.hold in live mode
                pause_res = await drone_tools.pause_mission("Controllo ispezione")
                assert pause_res["approved"] is True
                assert any(c[0] == "hold" for c in fake_system.calls)

                # Timeout reale se il drone non converge al target
                fake_system.simulate_stuck = True
                stuck_ack = await drone_tools.goto_waypoint(20.0, -5.0, 6.0)
                assert stuck_ack["status"] == "accepted"
                stuck_done = await ctrl.wait_for_operation(stuck_ack["operation_id"], timeout_s=2.0)
                assert stuck_done["status"] == "failed"
                assert stuck_done["reason_code"] == "OPERATION_TIMEOUT"
                assert stuck_done["errors"][0]["code"] == "OPERATION_TIMEOUT"
                assert stuck_done["evidence"]["events"][-1]["event"] == "action_failed"
                fake_system.simulate_stuck = False

                # Return to base usa goto_location a safe_altitude_m + land (MAI return_to_launch)
                rtb_ack = await drone_tools.return_to_base(safe_altitude_m=6.0)
                assert rtb_ack["status"] == "accepted"
                rtb_done = await ctrl.wait_for_operation(rtb_ack["operation_id"])
                assert rtb_done["status"] == "completed"
                assert not any(c[0] == "return_to_launch" for c in fake_system.calls)
                assert any(c[0] == "land" for c in fake_system.calls)
                assert rtb_done["evidence"]["telemetry"]["is_armed"] is False
            finally:
                await ctrl.shutdown()

        asyncio.run(scenario())

    def test_live_mode_single_connection_with_failsafe_monitor_enabled(self, monkeypatch):
        created_systems = 0
        fake_system = _FakeMavsdkSystem()
        orig_connect = fake_system.connect

        async def slow_connect(system_address: str):
            await asyncio.sleep(0.05)
            await orig_connect(system_address)

        fake_system.connect = slow_connect

        def system_factory():
            nonlocal created_systems
            created_systems += 1
            return fake_system

        fake_mavsdk = ModuleType("mavsdk")
        fake_mavsdk.System = system_factory
        fake_mavsdk_telemetry = ModuleType("mavsdk.telemetry")
        fake_mavsdk_telemetry.LandedState = SimpleNamespace(ON_GROUND="ON_GROUND")

        monkeypatch.setitem(sys.modules, "mavsdk", fake_mavsdk)
        monkeypatch.setitem(sys.modules, "mavsdk.telemetry", fake_mavsdk_telemetry)
        monkeypatch.setenv("SIM_MODE", "live")
        ctrl = drone_tools.reset_controller(
            sim_mode="live",
            enable_failsafe_monitor=True,
            failsafe_poll_interval_s=0.01,
            system_address="udpin://0.0.0.0:14540",
        )

        async def scenario():
            try:
                status_res, tel_res = await asyncio.gather(
                    drone_tools.get_drone_status(),
                    drone_tools.get_telemetry(),
                )
                assert status_res["approved"] is True
                assert tel_res["approved"] is True
                assert created_systems == 1
                assert len(fake_system.connected_addresses) == 1
            finally:
                await ctrl.shutdown()

        asyncio.run(scenario())

    def test_live_mode_blocks_diagonal_building_ramp_with_hover_drift(self, monkeypatch):
        fake_system = _FakeMavsdkSystem()
        fake_system.is_armed = True
        fake_system.cur_rel_alt = 6.08
        fake_system.cur_lat, fake_system.cur_lon = SafetyController.local_xy_to_gps(
            9.954, -0.056, fake_system.home_lat, fake_system.home_lon
        )

        fake_mavsdk = ModuleType("mavsdk")
        fake_mavsdk.System = lambda: fake_system
        fake_mavsdk_telemetry = ModuleType("mavsdk.telemetry")
        fake_mavsdk_telemetry.LandedState = SimpleNamespace(ON_GROUND="ON_GROUND")

        monkeypatch.setitem(sys.modules, "mavsdk", fake_mavsdk)
        monkeypatch.setitem(sys.modules, "mavsdk.telemetry", fake_mavsdk_telemetry)
        monkeypatch.setenv("SIM_MODE", "live")
        ctrl = drone_tools.reset_controller(
            sim_mode="live",
            enable_failsafe_monitor=False,
            system_address="udpin://0.0.0.0:14540",
        )

        async def scenario():
            try:
                res = await drone_tools.goto_waypoint(15.0, 15.0, 11.0)
                assert res["status"] == "rejected"
                assert res["approved"] is False
                assert res["reason_code"] == "OBSTACLE_COLLISION_RISK"
                assert fake_system.calls == []
            finally:
                await ctrl.shutdown()

        asyncio.run(scenario())
