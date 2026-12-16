import math
import os
from dataclasses import dataclass
from typing import List, Sequence, Tuple
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class NoFlyZone:
    name: str
    center_x: float
    center_y: float
    radius_m: float


@dataclass(frozen=True)
class BuildingObstacle:
    name: str
    center_x: float
    center_y: float
    half_x: float
    half_y: float
    height_m: float


@dataclass
class SafetyDecision:
    approved: bool
    reason_code: str
    message: str


@dataclass(frozen=True)
class FailsafeDecision:
    triggered: bool
    reason_code: str
    action: str  # "none" | "hold" | "return_to_base" | "land"
    message: str
    severity: str = "info"  # "info" | "warning" | "critical"
    safe_altitude_m: float | None = None


@dataclass(frozen=True)
class MissionPlanDecision:
    approved: bool
    reason_code: str
    message: str
    failed_step_index: int | None = None
    failed_step_type: str | None = None
    estimated_total_distance_m: float = 0.0
    estimated_remaining_battery_pct: float = 0.0


class SafetyController:
    """Validatore deterministico pre-esecuzione e motore failsafe sincronizzato con sim/industrial_site.sdf."""

    def __init__(
        self,
        max_x: float | None = None,
        max_y: float | None = None,
        min_alt: float | None = None,
        max_alt: float | None = None,
        min_battery_pct: float | None = None,
        safety_margin_m: float = 1.5,
        critical_battery_pct: float | None = None,
        max_telemetry_age_s: float | None = None,
        default_rtb_altitude_m: float = 6.0,
    ):
        self.max_x = max_x if max_x is not None else float(os.getenv("GEOFENCE_MAX_X_M", 35.0))
        self.max_y = max_y if max_y is not None else float(os.getenv("GEOFENCE_MAX_Y_M", 35.0))
        self.min_alt = min_alt if min_alt is not None else float(os.getenv("MIN_ALTITUDE_M", 2.0))
        self.max_alt = max_alt if max_alt is not None else float(os.getenv("MAX_ALTITUDE_M", 25.0))
        self.min_battery_pct = (
            min_battery_pct
            if min_battery_pct is not None
            else float(os.getenv("MIN_BATTERY_PCT", 20.0))
        )
        self.safety_margin_m = safety_margin_m
        self.critical_battery_pct = (
            critical_battery_pct
            if critical_battery_pct is not None
            else min(self.min_battery_pct, float(os.getenv("CRITICAL_BATTERY_PCT", 10.0)))
        )
        self.max_telemetry_age_s = (
            max_telemetry_age_s
            if max_telemetry_age_s is not None
            else float(os.getenv("MAX_TELEMETRY_AGE_S", 2.0))
        )
        self.default_rtb_altitude_m = default_rtb_altitude_m

        # Coordinate identiche a sim/industrial_site.sdf
        self.no_fly_zones: List[NoFlyZone] = [
            NoFlyZone(name="no_fly_zone_marker", center_x=0.0, center_y=18.0, radius_m=6.0)
        ]
        self.buildings: List[BuildingObstacle] = [
            BuildingObstacle("building_A", 15.0, 15.0, 3.0, 3.0, 8.0),
            BuildingObstacle("building_B", -15.0, 20.0, 4.0, 2.5, 10.0),
            BuildingObstacle("building_C", 20.0, -15.0, 2.5, 2.5, 6.0),
        ]

    @staticmethod
    def gps_to_local_xy(
        lat: float, lon: float, home_lat: float, home_lon: float
    ) -> Tuple[float, float]:
        """Converte coordinate WGS84 in metri locali ENU (x=Est, y=Nord) rispetto alla Home."""
        earth_radius = 6378137.0
        d_lat = math.radians(lat - home_lat)
        d_lon = math.radians(lon - home_lon)
        x_east = d_lon * earth_radius * math.cos(math.radians(home_lat))
        y_north = d_lat * earth_radius
        return x_east, y_north

    @staticmethod
    def local_xy_to_gps(
        x_east: float, y_north: float, home_lat: float, home_lon: float
    ) -> Tuple[float, float]:
        """Converte metri locali ENU (x=Est, y=Nord) in coordinate WGS84."""
        earth_radius = 6378137.0
        lat = home_lat + math.degrees(y_north / earth_radius)
        lon = home_lon + math.degrees(
            x_east / (earth_radius * math.cos(math.radians(home_lat)))
        )
        return lat, lon

    @staticmethod
    def _check_finite(**values: float) -> SafetyDecision | None:
        invalid = [k for k, v in values.items() if not isinstance(v, (int, float)) or not math.isfinite(v)]
        if invalid:
            return SafetyDecision(
                False,
                "INVALID_COORDINATES",
                f"Valori numerici non validi o non finiti per: {', '.join(invalid)}.",
            )
        return None

    @staticmethod
    def _segment_intersects_circle_2d(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        cx: float,
        cy: float,
        radius: float,
    ) -> Tuple[bool, float, float, float]:
        """Verifica analiticamente se il segmento 2D interseca il cerchio aperto di raggio `radius`."""
        dx = x2 - x1
        dy = y2 - y1
        len_sq = dx * dx + dy * dy
        if len_sq == 0.0:
            t = 0.0
        else:
            t = max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / len_sq))
        px = x1 + t * dx
        py = y1 + t * dy
        dist = math.hypot(px - cx, py - cy)
        return dist < radius, t, px, py

    @staticmethod
    def _segment_intersects_building_3d(
        x1: float,
        y1: float,
        z1: float,
        x2: float,
        y2: float,
        z2: float,
        building: BuildingObstacle,
        margin: float,
    ) -> Tuple[bool, float, float, float, float]:
        """Intersezione analitica segmento 3D contro AABB edificio espanso dal margine (slab Kay-Kajiya)."""
        min_x = building.center_x - building.half_x - margin
        max_x = building.center_x + building.half_x + margin
        min_y = building.center_y - building.half_y - margin
        max_y = building.center_y + building.half_y + margin
        max_z = building.height_m + margin

        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1

        t_min = 0.0
        t_max = 1.0

        for start, delta, low, high in (
            (x1, dx, min_x, max_x),
            (y1, dy, min_y, max_y),
        ):
            if abs(delta) < 1e-12:
                if start < low or start > high:
                    return False, 0.0, x1, y1, z1
            else:
                inv = 1.0 / delta
                t1 = (low - start) * inv
                t2 = (high - start) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False, 0.0, x1, y1, z1

        # Edificio occupa z <= max_z (dal suolo fino a height_m + margin)
        if abs(dz) < 1e-12:
            if z1 > max_z:
                return False, 0.0, x1, y1, z1
        else:
            t_hit = (max_z - z1) / dz
            if dz > 0.0:
                t_max = min(t_max, t_hit)
            else:
                t_min = max(t_min, t_hit)
            if t_min > t_max:
                return False, 0.0, x1, y1, z1

        hit_x = x1 + t_min * dx
        hit_y = y1 + t_min * dy
        hit_z = z1 + t_min * dz
        return True, t_min, hit_x, hit_y, hit_z

    def validate_telemetry_freshness(
        self, telemetry_age_s: float | None
    ) -> SafetyDecision:
        """Verifica che la telemetria usata per decisioni di volo sia valida e recente."""
        if (
            telemetry_age_s is None
            or not isinstance(telemetry_age_s, (int, float))
            or not math.isfinite(telemetry_age_s)
            or telemetry_age_s < 0.0
        ):
            return SafetyDecision(
                False,
                "INVALID_TELEMETRY_TIMESTAMP",
                "Età telemetria assente o non valida.",
            )

        if telemetry_age_s > self.max_telemetry_age_s:
            return SafetyDecision(
                False,
                "STALE_TELEMETRY",
                f"Telemetria non fresca ({telemetry_age_s:.2f}s > {self.max_telemetry_age_s:.2f}s).",
            )

        return SafetyDecision(
            True,
            "APPROVED",
            f"Telemetria fresca ({telemetry_age_s:.2f}s <= {self.max_telemetry_age_s:.2f}s).",
        )

    def validate_waypoint(
        self,
        x: float,
        y: float,
        alt_m: float,
        battery_pct: float,
        telemetry_age_s: float | None = None,
    ) -> SafetyDecision:
        finite_err = self._check_finite(x=x, y=y, alt_m=alt_m, battery_pct=battery_pct)
        if finite_err is not None:
            return finite_err

        if telemetry_age_s is not None:
            fresh_decision = self.validate_telemetry_freshness(telemetry_age_s)
            if not fresh_decision.approved:
                return fresh_decision

        # 1. Controllo batteria residua
        if battery_pct < self.min_battery_pct:
            return SafetyDecision(
                False,
                "LOW_BATTERY",
                f"Batteria al {battery_pct:.1f}% inferiore alla soglia minima ({self.min_battery_pct}%).",
            )

        # 2. Controllo quota operativa
        if not (self.min_alt <= alt_m <= self.max_alt):
            return SafetyDecision(
                False,
                "ALTITUDE_OUT_OF_BOUNDS",
                f"Quota {alt_m:.1f}m fuori dal range consentito [{self.min_alt}m, {self.max_alt}m].",
            )

        # 3. Controllo perimetro rettangolare arancione (-35 <= x,y <= +35)
        if abs(x) > self.max_x or abs(y) > self.max_y:
            return SafetyDecision(
                False,
                "GEOFENCE_VIOLATION",
                f"Punto ({x:.1f}, {y:.1f}) fuori dal geofence [{-self.max_x}, {self.max_x}]m.",
            )

        # 4. Controllo cilindro rosso No-Fly Zone
        for nfz in self.no_fly_zones:
            dist = math.hypot(x - nfz.center_x, y - nfz.center_y)
            if dist < (nfz.radius_m + self.safety_margin_m):
                return SafetyDecision(
                    False,
                    "NO_FLY_ZONE_VIOLATION",
                    f"Punto ({x:.1f}, {y:.1f}) dentro {nfz.name} (distanza {dist:.1f}m < {nfz.radius_m + self.safety_margin_m}m).",
                )

        # 5. Controllo collisione edifici (se quota <= altezza edificio + margine)
        for b in self.buildings:
            if alt_m <= (b.height_m + self.safety_margin_m):
                if (
                    abs(x - b.center_x) <= (b.half_x + self.safety_margin_m)
                    and abs(y - b.center_y) <= (b.half_y + self.safety_margin_m)
                ):
                    return SafetyDecision(
                        False,
                        "OBSTACLE_COLLISION_RISK",
                        f"Rischio collisione con {b.name} a quota {alt_m:.1f}m.",
                    )

        return SafetyDecision(
            True, "APPROVED", f"Waypoint ({x:.1f}, {y:.1f}, {alt_m:.1f}m) valido."
        )

    def validate_trajectory(
        self,
        start_x: float,
        start_y: float,
        target_x: float,
        target_y: float,
        alt_m: float,
        battery_pct: float,
        step_m: float = 0.5,
        start_alt_m: float | None = None,
        telemetry_age_s: float | None = None,
    ) -> SafetyDecision:
        """Valida analiticamente il segmento 3D da start a target rispetto a geofence, NFZ ed edifici."""
        if step_m <= 0:
            raise ValueError("step_m deve essere strettamente positivo.")

        fields_to_check = {
            "start_x": start_x,
            "start_y": start_y,
            "target_x": target_x,
            "target_y": target_y,
            "alt_m": alt_m,
            "battery_pct": battery_pct,
        }
        if start_alt_m is not None:
            fields_to_check["start_alt_m"] = start_alt_m

        finite_err = self._check_finite(**fields_to_check)
        if finite_err is not None:
            return finite_err

        target_decision = self.validate_waypoint(
            target_x, target_y, alt_m, battery_pct, telemetry_age_s=telemetry_age_s
        )
        if not target_decision.approved:
            return target_decision

        if abs(start_x) > self.max_x or abs(start_y) > self.max_y:
            return SafetyDecision(
                False,
                "GEOFENCE_VIOLATION",
                f"Punto di partenza ({start_x:.1f}, {start_y:.1f}) fuori dal geofence [{-self.max_x}, {self.max_x}]m.",
            )

        if start_alt_m is not None and start_alt_m > self.max_alt:
            return SafetyDecision(
                False,
                "ALTITUDE_OUT_OF_BOUNDS",
                f"Quota iniziale {start_alt_m:.1f}m oltre il limite massimo ({self.max_alt}m).",
            )

        z1 = float(alt_m) if start_alt_m is None else float(start_alt_m)

        # Intersezione analitica 2D con le No-Fly Zone (cilindri a qualsiasi quota)
        for nfz in self.no_fly_zones:
            effective_r = nfz.radius_m + self.safety_margin_m
            hit, _, hit_x, hit_y = self._segment_intersects_circle_2d(
                start_x, start_y, target_x, target_y, nfz.center_x, nfz.center_y, effective_r
            )
            if hit:
                dist = math.hypot(hit_x - nfz.center_x, hit_y - nfz.center_y)
                return SafetyDecision(
                    False,
                    "NO_FLY_ZONE_VIOLATION",
                    f"Traiettoria bloccata al punto ({hit_x:.1f}, {hit_y:.1f}): "
                    f"interseca {nfz.name} (distanza {dist:.1f}m < {effective_r:.1f}m).",
                )

        # Intersezione analitica 3D con gli edifici (inclusa la rampa di salita/discesa z1 -> alt_m)
        for b in self.buildings:
            hit, _, hit_x, hit_y, hit_z = self._segment_intersects_building_3d(
                start_x, start_y, z1, target_x, target_y, alt_m, b, self.safety_margin_m
            )
            if hit:
                return SafetyDecision(
                    False,
                    "OBSTACLE_COLLISION_RISK",
                    f"Traiettoria 3D bloccata in ({hit_x:.1f}, {hit_y:.1f}, {hit_z:.1f}m): "
                    f"rischio collisione con {b.name} (quota sicura > {b.height_m + self.safety_margin_m:.1f}m).",
                )

        return SafetyDecision(
            True,
            "APPROVED",
            f"Traiettoria da ({start_x:.1f}, {start_y:.1f}, {z1:.1f}m) a ({target_x:.1f}, {target_y:.1f}, {alt_m:.1f}m) valida.",
        )

    def validate_mission_plan(
        self,
        *,
        start_x: float,
        start_y: float,
        start_alt_m: float,
        battery_pct: float,
        waypoints: Sequence[Tuple[float, float, float]],
        takeoff_altitude_m: float | None = None,
        return_altitude_m: float = 6.0,
        telemetry_age_s: float | None = 0.0,
        battery_per_meter_pct: float = 0.15,
        base_step_battery_pct: float = 0.5,
    ) -> MissionPlanDecision:
        """Valida deterministicamente un intero piano di missione prima dell'esecuzione."""
        finite_err = self._check_finite(
            start_x=start_x,
            start_y=start_y,
            start_alt_m=start_alt_m,
            battery_pct=battery_pct,
            return_altitude_m=return_altitude_m,
        )
        if finite_err is not None:
            return MissionPlanDecision(False, finite_err.reason_code, finite_err.message)

        if telemetry_age_s is not None:
            fresh_decision = self.validate_telemetry_freshness(telemetry_age_s)
            if not fresh_decision.approved:
                return MissionPlanDecision(
                    False, fresh_decision.reason_code, fresh_decision.message
                )

        cur_x, cur_y, cur_alt = float(start_x), float(start_y), float(start_alt_m)
        sim_battery = float(battery_pct)
        total_distance = 0.0

        if takeoff_altitude_m is not None:
            takeoff_decision = self.validate_waypoint(
                cur_x,
                cur_y,
                float(takeoff_altitude_m),
                sim_battery,
                telemetry_age_s=telemetry_age_s,
            )
            if not takeoff_decision.approved:
                return MissionPlanDecision(
                    False,
                    takeoff_decision.reason_code,
                    f"Piano rifiutato al decollo: {takeoff_decision.message}",
                    failed_step_index=0,
                    failed_step_type="takeoff",
                    estimated_total_distance_m=0.0,
                    estimated_remaining_battery_pct=sim_battery,
                )
            climb_dist = abs(float(takeoff_altitude_m) - cur_alt)
            total_distance += climb_dist
            sim_battery = max(
                0.0, sim_battery - (1.0 + climb_dist * battery_per_meter_pct)
            )
            cur_alt = float(takeoff_altitude_m)

        for idx, wp in enumerate(waypoints, start=1):
            if len(wp) != 3:
                return MissionPlanDecision(
                    False,
                    "INVALID_COORDINATES",
                    f"Waypoint {idx} deve contenere esattamente (x, y, altitude_m).",
                    failed_step_index=idx,
                    failed_step_type="goto_waypoint",
                    estimated_total_distance_m=round(total_distance, 3),
                    estimated_remaining_battery_pct=round(sim_battery, 2),
                )
            wx, wy, walt = float(wp[0]), float(wp[1]), float(wp[2])
            seg_decision = self.validate_trajectory(
                cur_x,
                cur_y,
                wx,
                wy,
                walt,
                sim_battery,
                start_alt_m=cur_alt,
                telemetry_age_s=telemetry_age_s,
            )
            if not seg_decision.approved:
                return MissionPlanDecision(
                    False,
                    seg_decision.reason_code,
                    f"Piano rifiutato al waypoint {idx} ({wx:.1f}, {wy:.1f}, {walt:.1f}m): {seg_decision.message}",
                    failed_step_index=idx,
                    failed_step_type="goto_waypoint",
                    estimated_total_distance_m=round(total_distance, 3),
                    estimated_remaining_battery_pct=round(sim_battery, 2),
                )

            seg_dist = math.sqrt((wx - cur_x) ** 2 + (wy - cur_y) ** 2 + (walt - cur_alt) ** 2)
            total_distance += seg_dist
            sim_battery = max(
                0.0, sim_battery - (base_step_battery_pct + seg_dist * battery_per_meter_pct)
            )
            cur_x, cur_y, cur_alt = wx, wy, walt

        rtb_idx = len(waypoints) + 1
        rtb_decision = self.validate_trajectory(
            cur_x,
            cur_y,
            0.0,
            0.0,
            float(return_altitude_m),
            sim_battery,
            start_alt_m=cur_alt,
            telemetry_age_s=telemetry_age_s,
        )
        if not rtb_decision.approved:
            return MissionPlanDecision(
                False,
                rtb_decision.reason_code,
                f"Piano rifiutato al rientro verso Home: {rtb_decision.message}",
                failed_step_index=rtb_idx,
                failed_step_type="return_to_base",
                estimated_total_distance_m=round(total_distance, 3),
                estimated_remaining_battery_pct=round(sim_battery, 2),
            )

        rtb_dist = (
            math.sqrt(cur_x ** 2 + cur_y ** 2 + (float(return_altitude_m) - cur_alt) ** 2)
            + float(return_altitude_m)
        )
        total_distance += rtb_dist
        sim_battery = max(
            0.0, sim_battery - (base_step_battery_pct + rtb_dist * battery_per_meter_pct)
        )
        if sim_battery < self.min_battery_pct:
            return MissionPlanDecision(
                False,
                "LOW_BATTERY",
                (
                    f"Batteria stimata insufficiente per completare l'intera missione "
                    f"({sim_battery:.1f}% < {self.min_battery_pct}%)."
                ),
                failed_step_index=rtb_idx,
                failed_step_type="return_to_base",
                estimated_total_distance_m=round(total_distance, 3),
                estimated_remaining_battery_pct=round(sim_battery, 2),
            )

        return MissionPlanDecision(
            True,
            "APPROVED",
            (
                f"Piano completo approvato ({len(waypoints)} waypoint, "
                f"distanza stimata {total_distance:.1f}m, batteria finale stimata {sim_battery:.1f}%)."
            ),
            failed_step_index=None,
            failed_step_type=None,
            estimated_total_distance_m=round(total_distance, 3),
            estimated_remaining_battery_pct=round(sim_battery, 2),
        )

    def evaluate_failsafe(
        self,
        *,
        x: float | None,
        y: float | None,
        alt_m: float | None,
        battery_pct: float | None,
        telemetry_age_s: float | None,
        is_armed: bool,
    ) -> FailsafeDecision:
        """Valuta in modo deterministico se attivare un failsafe autonomo senza attendere l'LLM."""
        if not is_armed and (
            alt_m is None or (isinstance(alt_m, (int, float)) and math.isfinite(alt_m) and alt_m <= 0.3)
        ):
            return FailsafeDecision(
                triggered=False,
                reason_code="OK",
                action="none",
                message="Drone al suolo disarmato.",
                severity="info",
            )

        if (
            x is None
            or y is None
            or alt_m is None
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y, alt_m))
        ):
            return FailsafeDecision(
                triggered=True,
                reason_code="TELEMETRY_LOSS",
                action="land",
                message="Failsafe perdita telemetria di posizione: atterraggio immediato sul posto.",
                severity="critical",
            )

        fresh_decision = self.validate_telemetry_freshness(telemetry_age_s)
        if not fresh_decision.approved:
            return FailsafeDecision(
                triggered=True,
                reason_code="STALE_TELEMETRY",
                action="land",
                message=f"Failsafe telemetria non valida/stantia: {fresh_decision.message}",
                severity="critical",
            )

        if abs(x) > self.max_x or abs(y) > self.max_y or alt_m > (self.max_alt + 0.5):
            return FailsafeDecision(
                triggered=True,
                reason_code="GEOFENCE_BREACH_FAILSAFE",
                action="land",
                message=(
                    f"Failsafe violazione geofence a ({x:.1f}, {y:.1f}, {alt_m:.1f}m): "
                    "atterraggio immediato."
                ),
                severity="critical",
            )

        for nfz in self.no_fly_zones:
            if math.hypot(x - nfz.center_x, y - nfz.center_y) < nfz.radius_m:
                return FailsafeDecision(
                    triggered=True,
                    reason_code="NFZ_BREACH_FAILSAFE",
                    action="land",
                    message=f"Failsafe intrusione in {nfz.name}: atterraggio immediato.",
                    severity="critical",
                )

        if battery_pct is not None:
            if not isinstance(battery_pct, (int, float)) or not math.isfinite(battery_pct):
                return FailsafeDecision(
                    triggered=True,
                    reason_code="CRITICAL_BATTERY_FAILSAFE",
                    action="land",
                    message="Failsafe lettura batteria non valida: atterraggio immediato.",
                    severity="critical",
                )

            if battery_pct < self.critical_battery_pct:
                return FailsafeDecision(
                    triggered=True,
                    reason_code="CRITICAL_BATTERY_FAILSAFE",
                    action="land",
                    message=(
                        f"Failsafe batteria critica ({battery_pct:.1f}% < {self.critical_battery_pct}%): "
                        "atterraggio immediato sul posto."
                    ),
                    severity="critical",
                )

            if battery_pct < self.min_battery_pct:
                safe_alt = max(
                    self.min_alt,
                    min(max(alt_m, self.min_alt), self.default_rtb_altitude_m),
                )
                rtb_check = self.validate_trajectory(
                    x,
                    y,
                    0.0,
                    0.0,
                    safe_alt,
                    100.0,
                    start_alt_m=alt_m,
                    telemetry_age_s=0.0,
                )
                if rtb_check.approved:
                    return FailsafeDecision(
                        triggered=True,
                        reason_code="LOW_BATTERY_FAILSAFE",
                        action="return_to_base",
                        message=(
                            f"Failsafe batteria bassa ({battery_pct:.1f}% < {self.min_battery_pct}%): "
                            f"rientro autonomo alla base a {safe_alt:.1f}m."
                        ),
                        severity="warning",
                        safe_altitude_m=safe_alt,
                    )
                return FailsafeDecision(
                    triggered=True,
                    reason_code="LOW_BATTERY_FAILSAFE",
                    action="land",
                    message=(
                        f"Failsafe batteria bassa ({battery_pct:.1f}%) con percorso verso Home ostruito "
                        f"({rtb_check.reason_code}): atterraggio immediato sul posto."
                    ),
                    severity="critical",
                )

        return FailsafeDecision(
            triggered=False,
            reason_code="OK",
            action="none",
            message="Stato nominale.",
            severity="info",
        )
