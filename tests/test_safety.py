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


class TestExact3DTrajectoryAndInputs:
    def test_diagonal_3d_climb_entering_building_blocked(self, safety: SafetyController):
        # Da (10, 0, 6m) a (15, 15, 11m): il segmento entra nel box di sicurezza di building_A (z <= 9.5m)
        decision = safety.validate_trajectory(
            10.0, 0.0, 15.0, 15.0, 11.0, 100.0, start_alt_m=6.0
        )
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    def test_diagonal_3d_climb_with_live_hover_drift_blocked(self, safety: SafetyController):
        # Telemetria reale PX4: x=9.954, y=-0.056, z=6.08 -> (15, 15, 11m) deve comunque bloccare
        decision = safety.validate_trajectory(
            9.954, -0.056, 15.0, 15.0, 11.0, 100.0, start_alt_m=6.08
        )
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    def test_slight_live_altitude_overshoot_can_descend_safely(self, safety: SafetyController):
        decision = safety.validate_trajectory(
            0.0, 0.0, 0.0, 0.0, 10.0, 100.0, start_alt_m=25.2
        )
        assert decision.approved is True
        assert decision.reason_code == "APPROVED"

    def test_diagonal_3d_descent_entering_building_blocked(self, safety: SafetyController):
        # Da sopra building_A (15, 15, 11m) scendendo verso (10, 0, 5m) attraversa z <= 9.5m sopra l'edificio
        decision = safety.validate_trajectory(
            15.0, 15.0, 10.0, 0.0, 5.0, 100.0, start_alt_m=11.0
        )
        assert decision.approved is False
        assert decision.reason_code == "OBSTACLE_COLLISION_RISK"

    def test_vertical_climb_then_horizontal_overflight_approved(self, safety: SafetyController):
        climb = safety.validate_trajectory(
            10.0, 0.0, 10.0, 0.0, 11.0, 100.0, start_alt_m=6.0
        )
        assert climb.approved is True
        overflight = safety.validate_trajectory(
            10.0, 0.0, 15.0, 15.0, 11.0, 100.0, start_alt_m=11.0
        )
        assert overflight.approved is True

    def test_grazing_corner_caught_analytically_even_with_large_step(self, safety: SafetyController):
        # Anche con step_m=10.0, l'intersezione analitica rileva l'ingresso nella NFZ o su building_A
        nfz_decision = safety.validate_trajectory(
            7.0, 5.0, 7.0, 30.0, 15.0, 100.0, step_m=10.0
        )
        assert nfz_decision.approved is False
        assert nfz_decision.reason_code == "NO_FLY_ZONE_VIOLATION"

        bldg_decision = safety.validate_trajectory(
            10.0, 10.0, 11.0, 11.0, 5.0, 100.0, step_m=10.0, start_alt_m=5.0
        )
        assert bldg_decision.approved is False
        assert bldg_decision.reason_code == "OBSTACLE_COLLISION_RISK"

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_coordinates_rejected(self, safety: SafetyController, bad_val: float):
        wp = safety.validate_waypoint(bad_val, 0.0, 5.0, 100.0)
        assert wp.approved is False
        assert wp.reason_code == "INVALID_COORDINATES"

        traj = safety.validate_trajectory(0.0, 0.0, bad_val, 0.0, 5.0, 100.0)
        assert traj.approved is False
        assert traj.reason_code == "INVALID_COORDINATES"

    def test_out_of_geofence_start_point_rejected(self, safety: SafetyController):
        decision = safety.validate_trajectory(40.0, 0.0, 10.0, 0.0, 6.0, 100.0)
        assert decision.approved is False
        assert decision.reason_code == "GEOFENCE_VIOLATION"


class TestTelemetryFreshness:
    @pytest.mark.parametrize("age_s", [0.0, 1.5, 2.0])
    def test_fresh_telemetry_approved(self, safety: SafetyController, age_s: float):
        decision = safety.validate_telemetry_freshness(age_s)
        assert decision.approved is True
        assert decision.reason_code == "APPROVED"

    @pytest.mark.parametrize("age_s", [2.01, 5.0, 30.0])
    def test_stale_telemetry_rejected(self, safety: SafetyController, age_s: float):
        decision = safety.validate_telemetry_freshness(age_s)
        assert decision.approved is False
        assert decision.reason_code == "STALE_TELEMETRY"

    @pytest.mark.parametrize("bad_age", [None, -0.1, float("nan"), float("inf")])
    def test_invalid_telemetry_timestamp_rejected(self, safety: SafetyController, bad_age):
        decision = safety.validate_telemetry_freshness(bad_age)
        assert decision.approved is False
        assert decision.reason_code == "INVALID_TELEMETRY_TIMESTAMP"

    def test_waypoint_and_trajectory_reject_stale_telemetry(self, safety: SafetyController):
        wp = safety.validate_waypoint(0.0, 0.0, 5.0, 100.0, telemetry_age_s=3.0)
        assert wp.approved is False
        assert wp.reason_code == "STALE_TELEMETRY"

        traj = safety.validate_trajectory(
            0.0, 0.0, 5.0, 0.0, 5.0, 100.0, telemetry_age_s=3.0
        )
        assert traj.approved is False
        assert traj.reason_code == "STALE_TELEMETRY"


class TestDeterministicFailsafe:
    def test_disarmed_on_ground_no_failsafe(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=0.0, y=0.0, alt_m=0.0, battery_pct=5.0, telemetry_age_s=10.0, is_armed=False
        )
        assert res.triggered is False
        assert res.action == "none"

    def test_nominal_flight_no_failsafe(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=10.0, y=0.0, alt_m=6.0, battery_pct=80.0, telemetry_age_s=0.1, is_armed=True
        )
        assert res.triggered is False
        assert res.action == "none"

    def test_telemetry_loss_triggers_land(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=None, y=None, alt_m=None, battery_pct=80.0, telemetry_age_s=None, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "TELEMETRY_LOSS"
        assert res.action == "land"

    def test_stale_telemetry_airborne_triggers_land(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=5.0, y=0.0, alt_m=6.0, battery_pct=80.0, telemetry_age_s=4.0, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "STALE_TELEMETRY"
        assert res.action == "land"

    def test_geofence_breach_airborne_triggers_land(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=38.0, y=0.0, alt_m=6.0, battery_pct=80.0, telemetry_age_s=0.1, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "GEOFENCE_BREACH_FAILSAFE"
        assert res.action == "land"

    def test_nfz_intrusion_airborne_triggers_land(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=0.0, y=18.0, alt_m=6.0, battery_pct=80.0, telemetry_age_s=0.1, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "NFZ_BREACH_FAILSAFE"
        assert res.action == "land"

    def test_critical_battery_triggers_land(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=10.0, y=0.0, alt_m=6.0, battery_pct=8.0, telemetry_age_s=0.1, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "CRITICAL_BATTERY_FAILSAFE"
        assert res.action == "land"

    def test_low_battery_with_clear_path_triggers_rtb(self, safety: SafetyController):
        res = safety.evaluate_failsafe(
            x=10.0, y=0.0, alt_m=6.0, battery_pct=15.0, telemetry_age_s=0.1, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "LOW_BATTERY_FAILSAFE"
        assert res.action == "return_to_base"
        assert res.safe_altitude_m == 6.0

    def test_low_battery_with_nfz_blocking_home_triggers_land(self, safety: SafetyController):
        # Da (0, 30, 6) la traiettoria retta verso (0, 0) attraversa la NFZ a (0, 18)
        res = safety.evaluate_failsafe(
            x=0.0, y=30.0, alt_m=6.0, battery_pct=15.0, telemetry_age_s=0.1, is_armed=True
        )
        assert res.triggered is True
        assert res.reason_code == "LOW_BATTERY_FAILSAFE"
        assert res.action == "land"


class TestMissionPlanValidation:
    def test_valid_full_mission_plan_approved(self, safety: SafetyController):
        res = safety.validate_mission_plan(
            start_x=0.0,
            start_y=0.0,
            start_alt_m=0.0,
            battery_pct=100.0,
            takeoff_altitude_m=6.0,
            waypoints=[(10.0, 0.0, 6.0), (10.0, 0.0, 11.0), (15.0, 15.0, 11.0), (10.0, 5.0, 11.0)],
            return_altitude_m=6.0,
        )
        assert res.approved is True
        assert res.reason_code == "APPROVED"
        assert res.failed_step_index is None
        assert res.estimated_total_distance_m > 0.0
        assert res.estimated_remaining_battery_pct >= 20.0

    def test_plan_rejects_bad_takeoff_altitude(self, safety: SafetyController):
        res = safety.validate_mission_plan(
            start_x=0.0,
            start_y=0.0,
            start_alt_m=0.0,
            battery_pct=100.0,
            takeoff_altitude_m=30.0,
            waypoints=[(10.0, 0.0, 6.0)],
            return_altitude_m=6.0,
        )
        assert res.approved is False
        assert res.reason_code == "ALTITUDE_OUT_OF_BOUNDS"
        assert res.failed_step_index == 0
        assert res.failed_step_type == "takeoff"

    def test_plan_rejects_nfz_crossing_waypoint(self, safety: SafetyController):
        res = safety.validate_mission_plan(
            start_x=0.0,
            start_y=0.0,
            start_alt_m=0.0,
            battery_pct=100.0,
            takeoff_altitude_m=6.0,
            waypoints=[(0.0, 30.0, 6.0)],
            return_altitude_m=6.0,
        )
        assert res.approved is False
        assert res.reason_code == "NO_FLY_ZONE_VIOLATION"
        assert res.failed_step_index == 1
        assert res.failed_step_type == "goto_waypoint"

    def test_plan_rejects_blocked_return_path(self, safety: SafetyController):
        # Detour around NFZ to (0, 30) succeeds, but direct return from (0, 30) to (0, 0) crosses NFZ
        res = safety.validate_mission_plan(
            start_x=0.0,
            start_y=0.0,
            start_alt_m=0.0,
            battery_pct=100.0,
            takeoff_altitude_m=6.0,
            waypoints=[(10.0, 18.0, 6.0), (0.0, 30.0, 6.0)],
            return_altitude_m=6.0,
        )
        assert res.approved is False
        assert res.reason_code == "NO_FLY_ZONE_VIOLATION"
        assert res.failed_step_index == 3
        assert res.failed_step_type == "return_to_base"

    def test_plan_rejects_insufficient_battery_for_round_trip(self, safety: SafetyController):
        # Enough battery to take off (22% >= 20%), not enough to fly 60m and return above 20%
        res = safety.validate_mission_plan(
            start_x=0.0,
            start_y=0.0,
            start_alt_m=0.0,
            battery_pct=22.0,
            takeoff_altitude_m=6.0,
            waypoints=[(20.0, 0.0, 6.0)],
            return_altitude_m=6.0,
        )
        assert res.approved is False
        assert res.reason_code == "LOW_BATTERY"
