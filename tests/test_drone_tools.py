import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.mcp_server import drone_tools
from src.safety.controller import SafetyController


@pytest.fixture(autouse=True)
def reset_mock_controller(monkeypatch):
    monkeypatch.setenv("SIM_MODE", "mock")
    drone_tools.reset_controller(sim_mode="mock")
    yield
    drone_tools.reset_controller(sim_mode="mock")


class TestMockModeTools:
    def test_get_site_map_matches_industrial_site(self):
        site_map = drone_tools.get_site_map()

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

    def test_mock_mission_lifecycle(self):
        async def scenario():
            t0 = await drone_tools.get_telemetry()
            assert t0 == {
                "x": 0.0,
                "y": 0.0,
                "altitude_m": 0.0,
                "battery_pct": 100.0,
                "is_armed": False,
                "sim_mode": "mock",
            }

            takeoff = await drone_tools.arm_and_takeoff(6.0)
            assert takeoff["approved"] is True
            assert takeoff["telemetry"]["is_armed"] is True
            assert takeoff["telemetry"]["altitude_m"] == 6.0
            assert takeoff["telemetry"]["battery_pct"] < 100.0

            wp1 = await drone_tools.goto_waypoint(10.0, 0.0, 6.0)
            assert wp1["approved"] is True
            assert wp1["telemetry"]["x"] == 10.0
            assert wp1["telemetry"]["y"] == 0.0
            assert wp1["telemetry"]["battery_pct"] < takeoff["telemetry"]["battery_pct"]

            rtl = await drone_tools.return_to_home(safe_altitude_m=6.0)
            assert rtl["approved"] is True
            assert rtl["telemetry"]["x"] == 0.0
            assert rtl["telemetry"]["y"] == 0.0
            assert rtl["telemetry"]["altitude_m"] == 0.0
            assert rtl["telemetry"]["is_armed"] is False

        asyncio.run(scenario())

    def test_safety_barriers_block_unsafe_commands(self):
        async def scenario():
            # Decollo fuori quota consentita
            bad_takeoff = await drone_tools.arm_and_takeoff(30.0)
            assert bad_takeoff["approved"] is False
            assert bad_takeoff["reason_code"] == "ALTITUDE_OUT_OF_BOUNDS"
            assert (await drone_tools.get_telemetry())["is_armed"] is False

            # Goto da disarmato bloccato
            not_armed = await drone_tools.goto_waypoint(5.0, 0.0, 5.0)
            assert not_armed["approved"] is False
            assert not_armed["reason_code"] == "DRONE_NOT_ARMED"

            # Decollo valido
            assert (await drone_tools.arm_and_takeoff(6.0))["approved"] is True

            # Goto dentro NFZ bloccato (stato non aggiornato)
            nfz_res = await drone_tools.goto_waypoint(0.0, 18.0, 6.0)
            assert nfz_res["approved"] is False
            assert nfz_res["reason_code"] == "NO_FLY_ZONE_VIOLATION"
            t_after = await drone_tools.get_telemetry()
            assert (t_after["x"], t_after["y"]) == (0.0, 0.0)

            # Traiettoria verso (0, 30) che attraversa NFZ bloccata
            traj_res = await drone_tools.goto_waypoint(0.0, 30.0, 6.0)
            assert traj_res["approved"] is False
            assert traj_res["reason_code"] == "NO_FLY_ZONE_VIOLATION"

            # RTL a quota 60m (default PX4) bloccato dal SafetyController
            bad_rtl = await drone_tools.return_to_home(safe_altitude_m=60.0)
            assert bad_rtl["approved"] is False
            assert bad_rtl["reason_code"] == "ALTITUDE_OUT_OF_BOUNDS"

        asyncio.run(scenario())

    def test_fastmcp_registers_all_five_tools(self):
        async def check():
            tools = await drone_tools.mcp.list_tools()
            names = {t.name for t in tools}
            assert names == {
                "get_site_map",
                "get_telemetry",
                "arm_and_takeoff",
                "goto_waypoint",
                "return_to_home",
            }
            res = await drone_tools.mcp.call_tool("get_site_map", {})
            assert res is not None

        asyncio.run(check())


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
        self.cur_rel_alt = getattr(self, "_target_takeoff_alt", 5.0)
        self.landed_state_val = "IN_AIR"

    async def _goto_location(self, lat: float, lon: float, abs_alt: float, yaw: float):
        self.calls.append(("goto_location", lat, lon, abs_alt, yaw))
        self.cur_lat = lat
        self.cur_lon = lon
        self.cur_rel_alt = abs_alt - self.home_abs_alt

    async def _land(self):
        self.calls.append(("land",))
        self.cur_rel_alt = 0.0
        self.is_armed = False
        self.landed_state_val = "ON_GROUND"

    async def _return_to_launch(self):
        self.calls.append(("return_to_launch",))


class TestLiveModeWithMockedMavsdk:
    def test_live_mode_safety_and_enu_wgs84(self, monkeypatch):
        fake_system = _FakeMavsdkSystem()

        fake_mavsdk = ModuleType("mavsdk")
        fake_mavsdk.System = lambda: fake_system
        fake_mavsdk_telemetry = ModuleType("mavsdk.telemetry")
        fake_mavsdk_telemetry.LandedState = SimpleNamespace(ON_GROUND="ON_GROUND")

        monkeypatch.setitem(sys.modules, "mavsdk", fake_mavsdk)
        monkeypatch.setitem(sys.modules, "mavsdk.telemetry", fake_mavsdk_telemetry)
        monkeypatch.setenv("SIM_MODE", "live")
        drone_tools.reset_controller(sim_mode="live")

        async def scenario():
            t0 = await drone_tools.get_telemetry()
            assert fake_system.connected_addresses == ["udpin://0.0.0.0:14540"]
            assert t0["sim_mode"] == "live"
            assert t0["battery_pct"] == 92.0

            # Decollo valido
            res_takeoff = await drone_tools.arm_and_takeoff(6.0)
            assert res_takeoff["approved"] is True
            assert res_takeoff["telemetry"]["altitude_m"] == pytest.approx(6.0, abs=1e-3)

            # Waypoint bloccato: nessun comando MAVSDK inviato
            calls_before = len(fake_system.calls)
            res_blocked = await drone_tools.goto_waypoint(15.0, 15.0, 5.0)
            assert res_blocked["approved"] is False
            assert res_blocked["reason_code"] == "OBSTACLE_COLLISION_RISK"
            assert len(fake_system.calls) == calls_before

            # Waypoint valido: verifica conversione ENU -> WGS84
            res_wp = await drone_tools.goto_waypoint(10.0, -5.0, 6.0)
            assert res_wp["approved"] is True
            assert res_wp["telemetry"]["x"] == pytest.approx(10.0, abs=1e-3)
            assert res_wp["telemetry"]["y"] == pytest.approx(-5.0, abs=1e-3)
            exp_lat, exp_lon = SafetyController.local_xy_to_gps(
                10.0, -5.0, fake_system.home_lat, fake_system.home_lon
            )
            goto_call = [c for c in fake_system.calls if c[0] == "goto_location"][-1]
            assert goto_call[1] == pytest.approx(exp_lat, abs=1e-8)
            assert goto_call[2] == pytest.approx(exp_lon, abs=1e-8)

            # Return to home usa goto_location a safe_altitude_m + land (MAI return_to_launch)
            res_rtl = await drone_tools.return_to_home(safe_altitude_m=6.0)
            assert res_rtl["approved"] is True
            assert not any(c[0] == "return_to_launch" for c in fake_system.calls)
            assert any(c[0] == "land" for c in fake_system.calls)
            assert res_rtl["telemetry"]["is_armed"] is False

        asyncio.run(scenario())
