"""
Per-simulation settings: the drone and mission configuration, and the scenario it flies in.

config.py holds the defaults. Each Simulation gets its own SimConfig (and Scenario), so two
simulations never share settings: changing one simulation's battery or ceiling can't leak
into another. No pygame here.
"""

import copy
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple

import config

# Limits the operator can choose between (the setup panel's steppers stay inside them).
BATTERY_MINUTES_RANGE = (1, 60)        # full charge, in minutes of hovering
MAX_ALTITUDE_RANGE = (60, 800)         # metres above lake level
STRATEGIES = {
    "probability": "Probability",      # greedy: densest likely area, discounted by distance
    "lawnmower": "Sweep",              # back-and-forth lanes over the whole area
    "spiral": "Spiral",                # expanding square spiral out from the last known position
}
DETECTION_MODES = ("stochastic", "threshold")


@dataclass
class SimConfig:
    """
    How one simulated drone is set up.

    battery_capacity: seconds of hovering on a full charge.
    max_altitude: highest the drone may fly, in metres above lake level. Ground or vegetation
        that would need more (plus min_clearance) is an obstacle it flies around.
    launch: tile the drone launches from (and lands at), or None to launch at the last known position.
    strategy: how autonomous search picks where to go next (see STRATEGIES).
    detection: "stochastic" - each look at a tile spots a person there with its probability of
        detection (the same number the belief update uses); "threshold" - the old rule:
        always spotted at or above target_identifier.DETECT_THRESHOLD visibility.
    under_canopy: the drone may drop through a clearing and search between the trunks where the
        crowns hide the ground from above (slower, shorter view, far better look at the forest floor).
    """
    battery_capacity: float = config.BATTERY_CAPACITY
    max_altitude: float = config.DRONE_MAX_ALTITUDE
    cruise_height: float = config.CRUISE_HEIGHT
    min_clearance: float = config.MIN_CLEARANCE
    speed: float = config.DRONE_SPEED
    acceleration: Optional[float] = config.DRONE_ACCELERATION
    launch: Optional[Tuple[int, int]] = None
    strategy: str = "probability"
    detection: str = "stochastic"
    under_canopy: bool = True      # may drop below the trees to search where the crowns hide the ground

    @property
    def battery_minutes(self) -> float:
        return self.battery_capacity / 60.0

    def copy(self, **changes) -> "SimConfig":
        """An independent copy, with any fields changed."""
        new = copy.deepcopy(self)
        for name, value in changes.items():
            if not hasattr(new, name):
                raise AttributeError(f"SimConfig has no setting {name!r}")
            setattr(new, name, value)
        return new

    def describe(self) -> str:
        """One line for the dashboard, e.g. "4 min · 400 m · Probability"."""
        return (f"{self.battery_minutes:g} min · {self.max_altitude:.0f} m · "
                f"{STRATEGIES.get(self.strategy, self.strategy)}")

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Scenario:
    """
    Everything that makes two simulations face the same search: the map (seed, size,
    landscape), the weather, who is missing and where they were last seen. objects, once
    known, pins down exactly where the person (and every animal and rock) is, so cloned
    simulations search for the same person in the same place.
    """
    seed: Optional[int] = None
    width: int = config.MAP_WIDTH
    height: int = config.MAP_HEIGHT
    landscape: dict = field(default_factory=lambda: {"cover": "MIXED", "fields": True, "trails": True})
    weather: str = "CLEAR"
    lkp: Optional[Tuple[int, int]] = None
    person_type: str = "TOURIST"
    elapsed_hours: float = 1.0
    objects: Optional[dict] = None

    def copy(self, **changes) -> "Scenario":
        new = copy.deepcopy(self)
        for name, value in changes.items():
            if not hasattr(new, name):
                raise AttributeError(f"Scenario has no setting {name!r}")
            setattr(new, name, value)
        return new


def clamp_battery_minutes(minutes: float) -> float:
    low, high = BATTERY_MINUTES_RANGE
    return max(low, min(high, minutes))


def clamp_max_altitude(metres: float) -> float:
    low, high = MAX_ALTITUDE_RANGE
    return max(low, min(high, metres))
