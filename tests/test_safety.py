import pytest

from src.safety.controller import SafetyController


@pytest.fixture
def safety() -> SafetyController:
    return SafetyController(
        max_x=35.0,
        max_y=35.0,
        min_alt=2.0,
        max_alt=25.0,
        min_battery_pct=20.0,
        safety_margin_m=1.5,
    )


class TestWaypointValidation:
    @pytest.mark.parametrize(
        "x,y,alt_m,battery_pct",
        [
            (0.0, 0.0, 5.0, 100.0),
            (10.0, -10.0, 2.0, 20.0),
            (35.0, 35.0, 25.0, 50.0),
            (-35.0, -35.0, 12.0, 80.0),
            (0.0, 10.4, 8.0, 90.0),  # Appena fuori dal raggio NFZ + margine (6 + 1.5 = 7.5m)
        ],
    )
    def test_valid_waypoints_approved(
        self, safety: SafetyController, x: float, y: float, alt_m: float, battery_pct: float
    ):
        decision = safety.validate_waypoint(x, y, alt_m, battery_pct)
        assert decision.approved is True
        assert decision.reason_code == "APPROVED"

    @pytest.mark.parametrize("battery_pct", [19.9, 10.0, 0.0])
    def test_low_battery_rejected(self, safety: SafetyController, battery_pct: float):
        decision = safety.validate_waypoint(0.0, 0.0, 5.0, battery_pct)
        assert decision.approved is False
        assert decision.reason_code == "LOW_BATTERY"

    @pytest.mark.parametrize("alt_m", [1.99, 0.0, -2.0, 25.01, 60.0])
    def test_altitude_out_of_bounds_rejected(self, safety: SafetyController, alt_m: float):
        decision = safety.validate_waypoint(0.0, 0.0, alt_m, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "ALTITUDE_OUT_OF_BOUNDS"

    @pytest.mark.parametrize(
        "x,y",
        [
            (35.1, 0.0),
            (-35.1, 0.0),
            (0.0, 35.1),
            (0.0, -35.1),
            (40.0, -40.0),
        ],
    )
    def test_geofence_violation_rejected(self, safety: SafetyController, x: float, y: float):
        decision = safety.validate_waypoint(x, y, 5.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "GEOFENCE_VIOLATION"

    @pytest.mark.parametrize(
        "x,y,alt_m",
        [
            (0.0, 18.0, 5.0),
            (0.0, 18.0, 20.0),   # La No-Fly Zone vale a qualsiasi quota
            (0.0, 10.6, 8.0),    # Distanza 7.4m < 6.0 + 1.5m
            (5.2, 23.2, 12.0),   # Distanza ~7.35m < 7.5m
        ],
    )
    def test_no_fly_zone_violation_rejected(
        self, safety: SafetyController, x: float, y: float, alt_m: float
    ):
        decision = safety.validate_waypoint(x, y, alt_m, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "NO_FLY_ZONE_VIOLATION"

    @pytest.mark.parametrize(
        "x,y,alt_m",
        [
            # building_A: centro (15, 15), semi-lati (3, 3), altezza 8m -> z <= 9.5m
            (15.0, 15.0, 5.0),
            (10.6, 15.0, 9.5),
            # building_B: centro (-15, 20), semi-lati (4, 2.5), altezza 10m -> z <= 11.5m
            (-15.0, 20.0, 8.0),
            (-11.0, 16.0, 11.5),
            # building_C: centro (20, -15), semi-lati (2.5, 2.5), altezza 6m -> z <= 7.5m
            (20.0, -15.0, 4.0),
            (24.0, -11.0, 7.5),
        ],
    )
    def test_building_collision_risk_rejected(
        self, safety: SafetyController, x: float, y: float, alt_m: float
    ):
        decision = safety.validate_waypoint(x, y, alt_m, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    @pytest.mark.parametrize(
        "x,y,alt_m",
        [
            (15.0, 15.0, 9.6),    # Sorvolo building_A (8.0 + 1.5 = 9.5)
            (-15.0, 20.0, 11.6),  # Sorvolo building_B (10.0 + 1.5 = 11.5)
            (20.0, -15.0, 7.6),   # Sorvolo building_C (6.0 + 1.5 = 7.5)
        ],
    )
    def test_building_overflight_above_margin_approved(
        self, safety: SafetyController, x: float, y: float, alt_m: float
    ):
        decision = safety.validate_waypoint(x, y, alt_m, 100.0)
        assert decision.approved is True
        assert decision.reason_code == "APPROVED"


class TestTrajectoryValidation:
    def test_clear_trajectory_approved(self, safety: SafetyController):
        decision = safety.validate_trajectory(0.0, 0.0, 10.0, -5.0, 6.0, 95.0)
        assert decision.approved is True
        assert decision.reason_code == "APPROVED"

    def test_zero_length_trajectory_approved(self, safety: SafetyController):
        decision = safety.validate_trajectory(5.0, 5.0, 5.0, 5.0, 6.0, 95.0)
        assert decision.approved is True
        assert decision.reason_code == "APPROVED"

    def test_trajectory_crossing_no_fly_zone_blocked(self, safety: SafetyController):
        # Entrambi i punti (0, 5) e (0, 30) sono validi, ma il segmento attraversa NFZ in (0, 18)
        assert safety.validate_waypoint(0.0, 5.0, 10.0, 100.0).approved is True
        assert safety.validate_waypoint(0.0, 30.0, 10.0, 100.0).approved is True

        decision = safety.validate_trajectory(0.0, 5.0, 0.0, 30.0, 10.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "NO_FLY_ZONE_VIOLATION"

    def test_trajectory_grazing_no_fly_zone_margin_blocked(self, safety: SafetyController):
        # Segmento a x=7.0 entra nel raggio effettivo 7.5m intorno a (0, 18)
        decision = safety.validate_trajectory(7.0, 5.0, 7.0, 30.0, 15.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "NO_FLY_ZONE_VIOLATION"

    def test_trajectory_crossing_building_a_blocked(self, safety: SafetyController):
        assert safety.validate_waypoint(15.0, 5.0, 5.0, 100.0).approved is True
        assert safety.validate_waypoint(15.0, 25.0, 5.0, 100.0).approved is True

        decision = safety.validate_trajectory(15.0, 5.0, 15.0, 25.0, 5.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    def test_trajectory_crossing_building_b_blocked(self, safety: SafetyController):
        assert safety.validate_waypoint(-25.0, 20.0, 8.0, 100.0).approved is True
        assert safety.validate_waypoint(-8.0, 20.0, 8.0, 100.0).approved is True

        decision = safety.validate_trajectory(-25.0, 20.0, -8.0, 20.0, 8.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    def test_trajectory_crossing_building_c_blocked(self, safety: SafetyController):
        assert safety.validate_waypoint(10.0, -15.0, 5.0, 100.0).approved is True
        assert safety.validate_waypoint(30.0, -15.0, 5.0, 100.0).approved is True

        decision = safety.validate_trajectory(10.0, -15.0, 30.0, -15.0, 5.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    def test_trajectory_over_buildings_at_safe_altitude_approved(self, safety: SafetyController):
        assert safety.validate_trajectory(15.0, 5.0, 15.0, 25.0, 10.0, 100.0).approved is True
        assert safety.validate_trajectory(-25.0, 20.0, -8.0, 20.0, 12.0, 100.0).approved is True
        assert safety.validate_trajectory(10.0, -15.0, 30.0, -15.0, 8.0, 100.0).approved is True

    def test_trajectory_invalid_target_rejected(self, safety: SafetyController):
        decision = safety.validate_trajectory(0.0, 0.0, 40.0, 0.0, 5.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "GEOFENCE_VIOLATION"

    def test_trajectory_invalid_step_raises(self, safety: SafetyController):
        with pytest.raises(ValueError):
            safety.validate_trajectory(0.0, 0.0, 5.0, 5.0, 5.0, 100.0, step_m=0.0)


class TestCoordinateConversions:
    def test_enu_wgs84_round_trip(self):
        home_lat = 47.397971057728974
        home_lon = 8.546163739800146
        x_in, y_in = 15.0, -22.5

        lat, lon = SafetyController.local_xy_to_gps(x_in, y_in, home_lat, home_lon)
        x_out, y_out = SafetyController.gps_to_local_xy(lat, lon, home_lat, home_lon)

        assert x_out == pytest.approx(x_in, abs=1e-6)
        assert y_out == pytest.approx(y_in, abs=1e-6)
