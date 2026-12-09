import math
import os
from dataclasses import dataclass
from typing import List, Tuple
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


class SafetyController:
    """Validatore deterministico pre-esecuzione sincronizzato con sim/industrial_site.sdf."""

    def __init__(
        self,
        max_x: float | None = None,
        max_y: float | None = None,
        min_alt: float | None = None,
        max_alt: float | None = None,
        min_battery_pct: float | None = None,
        safety_margin_m: float = 1.5,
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

    def validate_waypoint(
        self, x: float, y: float, alt_m: float, battery_pct: float
    ) -> SafetyDecision:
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
    ) -> SafetyDecision:
        """Valida il waypoint target e campiona il segmento rettilineo da start a target."""
        if step_m <= 0:
            raise ValueError("step_m deve essere strettamente positivo.")

        target_decision = self.validate_waypoint(target_x, target_y, alt_m, battery_pct)
        if not target_decision.approved:
            return target_decision

        dx = target_x - start_x
        dy = target_y - start_y
        distance = math.hypot(dx, dy)
        if distance == 0.0:
            return target_decision

        num_steps = max(1, math.ceil(distance / step_m))
        for i in range(1, num_steps):
            t = i / num_steps
            sample_x = start_x + dx * t
            sample_y = start_y + dy * t
            decision = self.validate_waypoint(sample_x, sample_y, alt_m, battery_pct)
            if not decision.approved:
                return SafetyDecision(
                    False,
                    decision.reason_code,
                    f"Traiettoria bloccata al punto intermedio ({sample_x:.1f}, {sample_y:.1f}): {decision.message}",
                )

        return SafetyDecision(
            True,
            "APPROVED",
            f"Traiettoria da ({start_x:.1f}, {start_y:.1f}) a ({target_x:.1f}, {target_y:.1f}, {alt_m:.1f}m) valida.",
        )
