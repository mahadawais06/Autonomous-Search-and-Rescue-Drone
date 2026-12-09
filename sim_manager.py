"""
Several independent simulations at once, for an operator trainer: create, clone, run,
pause, reset and compare them.

Each entry owns its Simulation outright: its own map copy, drone, missing person, belief map,
battery and ceiling settings, search strategy, random generators and dialogue. Nothing
mutable is shared, so whatever happens in one simulation can't leak into another. They are
all stepped on one thread, one after another, which keeps every run reproducible.
No pygame here.
"""

import csv
import time
from dataclasses import dataclass, field

from sim_config import SimConfig, Scenario, STRATEGIES
from simulation import Simulation, BATTERY_OUTCOMES, OUTCOME_FOUND

VIEW_STYLES = {
    "terrain": "Terrain",        # satellite map: vegetation and land
    "heatmap": "Heatmap",        # live probability map over the terrain
    "obstacles": "Obstacles",    # elevation colors and every tile above the ceiling
    "tactical": "Tactical",      # minimal: obstacles, searched area, route and drone only
}
SPEEDS = (1, 4, 16)              # how many times real time a running simulation is stepped
MAX_STEP = 0.25                  # seconds: each update is at most this long, however fast it runs
COMPARE_COLUMNS = [              # (metric key, heading) of the comparison table
    ("state", "State"),
    ("time_to_find", "Time to find (s)"),
    ("area_covered", "Area covered %"),
    ("battery_used", "Battery used %"),
    ("replans", "Replans"),
    ("probability_cleared", "Prob. cleared %"),
    ("distance_flown", "Distance (tiles)"),
    ("operator_actions", "Operator inputs"),
]
# Experiment presets: which setting to vary, and the values (see SimulationManager.experiment).
# kind: (button title, what the note calls the setting, [(setting, value), ...])
EXPERIMENTS = {
    "strategy": ("Strategies", "Strategy", [("strategy", key) for key in STRATEGIES]),
    "ceiling": ("Ceilings", "Ceiling", [("max_altitude", m) for m in (400.0, 300.0, 200.0)]),
    "battery": ("Batteries", "Battery", [("battery_capacity", s) for s in (240.0, 480.0)]),
    "guidance": ("Guidance", "Guidance", [("guidance", True), ("guidance", False)]),
    "canopy": ("Under trees", "Under the canopy", [("under_canopy", True), ("under_canopy", False)]),
}


@dataclass
class SimEntry:
    id: int
    name: str
    sim: Simulation
    view_style: str = "terrain"
    speed: int = 1
    paused: bool = False
    note: str = ""                       # what this variant changes, e.g. "Strategy: Sweep"
    created: float = field(default_factory=time.monotonic)

    @property
    def finished(self) -> bool:
        s = self.sim
        return (s.mission_summary is not None or s.landed or s.outcome in BATTERY_OUTCOMES
                or s.outcome == OUTCOME_FOUND)

    @property
    def ready(self) -> bool:
        """Mission set up but not started yet."""
        return self.sim.mission is not None and self.sim.elapsed == 0

    def state_label(self) -> str:
        s = self.sim
        if s.mission is None:
            return "Setup"
        if s.outcome == OUTCOME_FOUND:
            return "Found"
        if s.outcome is not None:
            return {"low_battery": "Landed", "battery_depleted": "Lost", "aborted": "Aborted"}.get(s.outcome, s.outcome)
        if self.paused:
            return "Ready" if s.elapsed == 0 else "Paused"
        return "Returning" if s.returning_home else "Running"


class SimulationManager:
    def __init__(self, log=None):
        self.entries = []
        self._next_id = 1
        self.global_style = None          # a view style for every simulation, or None: each its own
        self.log = log or (lambda *_: None)

    # --- Creating ---

    def add(self, sim: Simulation, name: str = None, view_style: str = "terrain", paused: bool = False,
            note: str = "") -> SimEntry:
        entry = SimEntry(self._next_id, name or f"Sim {self._next_id}", sim, view_style, paused=paused, note=note)
        self._next_id += 1
        self.entries.append(entry)
        sim.paused = paused
        return entry

    def create(self, scenario: Scenario = None, config: SimConfig = None, name: str = None,
               paused: bool = True) -> SimEntry:
        """A new simulation of a scenario (a new random one if None)."""
        scenario = scenario or Scenario()
        sim = Simulation.from_scenario(scenario, config, log=self.log)
        return self.add(sim, name, paused=paused)

    def clone(self, entry: SimEntry, name: str = None, copy_guidance: bool = True, note: str = "",
              **config_changes) -> SimEntry:
        """
        A new simulation facing exactly the same search: same map, same person in the same
        place, same weather, same last known position. Starts at the beginning, paused, so the
        trainer can change its settings first. config_changes vary the drone (e.g.
        strategy="lawnmower", max_altitude=250). copy_guidance: also copy the operator's
        boosts, set values and exclusions from the original.
        """
        source = entry.sim
        scenario = source.scenario.copy()
        sim = Simulation.from_scenario(scenario, source.config.copy(**config_changes), log=self.log,
                                       terrain=source.terrain)
        sim.config.launch = source.config.launch
        if source.mission is not None and sim.mission is None and source.lkp is not None:
            sim.post_lkp_setup(source.lkp, objects=dict(source.mission.objects))
        if copy_guidance and source.belief is not None and sim.belief is not None:
            sim.belief.weight = source.belief.weight.copy()
            sim.belief.excluded = source.belief.excluded.copy()
            sim.belief._changed()
            sim.operator_actions = 0
        new = self.add(sim, name or f"{entry.name} copy", entry.view_style, paused=True, note=note)
        new.speed = entry.speed
        return new

    def experiment(self, entry: SimEntry, kind: str) -> list:
        """
        Controlled experiment: clones of entry's scenario that differ in one setting only
        (EXPERIMENTS[kind]). Returns the new entries, all paused at the start.
        """
        _, setting_name, variants = EXPERIMENTS[kind]
        made = []
        for setting, value in variants:
            if setting == "guidance":
                label = "with guidance" if value else "no guidance"
                made.append(self.clone(entry, f"{entry.name} · {label}", copy_guidance=value,
                                       note=f"Guidance: {label}"))
                continue
            if setting == "strategy":
                label = STRATEGIES[value]
            elif setting == "under_canopy":
                label = "flies under trees" if value else "stays above trees"
            elif setting == "max_altitude":
                label = f"{value:.0f} m ceiling"
            else:
                label = f"{value / 60:g} min battery"
            made.append(self.clone(entry, f"{entry.name} · {label}", note=f"{setting_name}: {label}",
                                   **{setting: value}))
        return made

    def remove(self, entry: SimEntry):
        if entry in self.entries:
            self.entries.remove(entry)

    def remove_all(self):
        self.entries.clear()

    def reset(self, entry: SimEntry):
        """Start the same scenario again from the beginning (paused), keeping its settings."""
        source = entry.sim
        if source.mission is None:
            return
        sim = Simulation.from_scenario(source.scenario.copy(), source.config, log=self.log, terrain=source.terrain)
        entry.sim = sim
        entry.paused = True
        sim.paused = True

    # --- Running ---

    def set_paused(self, entry: SimEntry, paused: bool):
        entry.paused = paused
        entry.sim.paused = paused

    def step(self, dt: float, only=None):
        """Advance every running simulation (or just `only`) by dt real seconds at its own speed."""
        for entry in self.entries:
            if only is not None and entry is not only:
                continue
            if entry.paused or entry.sim.mission is None or entry.finished:
                continue
            remaining = dt * entry.speed
            while remaining > 1e-9:
                step = min(MAX_STEP, remaining)
                entry.sim.update(step)
                remaining -= step

    def run_to_end(self, budget: float = 0.03, max_seconds: float = 3600.0, dt: float = 0.1) -> bool:
        """
        Fast-forward every unpaused, unfinished simulation without drawing, for about budget
        wall-clock seconds (call every frame). Returns True once all of them are done.
        """
        todo = [e for e in self.entries if not e.paused and e.sim.mission is not None and not e.finished
                and e.sim.elapsed < max_seconds]
        if not todo:
            return True
        share = budget / len(todo)
        for entry in todo:
            entry.sim.run_headless(max_seconds=max_seconds, dt=dt, budget=share)
        return False

    # --- Comparing ---

    def comparison(self, entries=None) -> list:
        """One row per simulation: its name, settings and metrics (see COMPARE_COLUMNS)."""
        rows = []
        for entry in entries or self.entries:
            metrics = entry.sim.metrics()
            metrics["state"] = entry.state_label()
            rows.append({"name": entry.name, "strategy": STRATEGIES.get(entry.sim.config.strategy),
                         "battery_min": entry.sim.config.battery_minutes,
                         "ceiling_m": entry.sim.config.max_altitude, "note": entry.note,
                         "seed": entry.sim.scenario.seed, **metrics})
        return rows

    def export_csv(self, path: str, entries=None) -> str:
        rows = self.comparison(entries)
        if not rows:
            return path
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def style_for(self, entry: SimEntry) -> str:
        return self.global_style or entry.view_style
