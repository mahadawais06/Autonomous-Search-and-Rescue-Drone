"""
Search-and-rescue simulation: terrain, drone movement, and mission flow.

There is no pygame in this file, so the whole simulation can run headless
and be tested with pytest. The pygame front end (game.py) feeds it operator
input and dt each frame, then draws its state with renderer.py.
"""

import math
import random
import time
from collections import Counter

import numpy as np

from astar import astar
from battery import Battery, routes_home, flight_cost
from belief import BeliefMap, BOOST_FACTOR, detection_probability
from dialogue import Dialogue, PLAN, REPLAN, BELIEF, OBSTACLE, BATTERY, OPERATOR, FOUND
from sim_config import SimConfig, Scenario, clamp_max_altitude, clamp_battery_minutes, STRATEGIES
from strategies import make_strategy, octile
from config import (MAP_WIDTH, MAP_HEIGHT, DRONE_SPEED, DRONE_ACCELERATION, DRONE_SENSOR_RADIUS,
                    TURN_SPEED, TURN_SMOOTHING, LOOK_AHEAD, REST_TIME, EQUAL_SPEED_ALL_DIRECTIONS,
                    CRUISE_HEIGHT, ALTITUDE_SMOOTHING, MIN_CLEARANCE, BATTERY_CAPACITY,
                    RETURN_RESERVE, RETURN_MARGIN, CLIMB_DRAIN, UNDER_CANOPY_SPEED, VERTICAL_SPEED,
                    UNDER_CANOPY_HEIGHT)
from mission import Mission, PERSON_LABELS
from motion import lerp_point, HEADING_ANGLES, ease_angle, look_ahead_angle
from probability import build_probability_map, person_spawn_map, normalize, weather_behavior
from rover import Rover, SUCCESS, STUCK
from target_identifier import (place_objects, BLOCKING_TILES, is_person, heading_toward,
                               PERSON_TYPE_WEIGHTS, object_counts, weather_effects, weather_label,
                               terrain_name, cover_factor, cover_under_canopy)
from grid import Grid
from world import TerrainMap, MIN_START_AREA_SHARE

# How a mission ended (Simulation.outcome). None while the mission is still running.
OUTCOME_FOUND = "found"                         # person identified
OUTCOME_LOW_BATTERY = "low_battery"             # flew home and landed before the battery ran out
OUTCOME_BATTERY_DEPLETED = "battery_depleted"   # battery ran out in the air
OUTCOME_ABORTED = "aborted"                     # operator ended the mission early
BATTERY_OUTCOMES = (OUTCOME_LOW_BATTERY, OUTCOME_BATTERY_DEPLETED)


def box_tiles(corner_a: tuple, corner_b: tuple, start_near: tuple = None) -> list:
    """
    Tiles of the box between two corners, in back-and-forth lanes along its longer
    side (like mowing a lawn), so the drone sweeps instead of jumping around.
    If start_near is given, the sweep starts from the corner closest to it.
    """
    x0, x1 = sorted((corner_a[0], corner_b[0]))
    y0, y1 = sorted((corner_a[1], corner_b[1]))
    xs = list(range(x0, x1 + 1))
    ys = list(range(y0, y1 + 1))
    if start_near is not None:
        if abs(start_near[0] - x1) < abs(start_near[0] - x0):
            xs.reverse()
        if abs(start_near[1] - y1) < abs(start_near[1] - y0):
            ys.reverse()

    tiles = []
    if x1 - x0 >= y1 - y0:          # wider than tall: horizontal lanes
        for i, y in enumerate(ys):
            lane = xs if i % 2 == 0 else xs[::-1]
            tiles += [(x, y) for x in lane]
    else:                           # taller than wide: vertical lanes
        for i, x in enumerate(xs):
            lane = ys if i % 2 == 0 else ys[::-1]
            tiles += [(x, y) for y in lane]
    return tiles


START_CLEAR_RADIUS = 5   # tiles around the launch point kept free of objects, so nothing is found at once
NOTICE_SECONDS = 3.0     # how long a message to the operator stays on screen

# Autonomous replanning (see Simulation._check_replan).
REPLAN_INTERVAL = 0.5    # mission seconds between checks of whether the current plan went stale
BETTER_GOAL = 1.6        # switch goals if another is this many times better (probability strategy)
OPERATOR_BETTER = 1.15   # ...or only this much better right after the operator changed the map
STALE_GOAL = 0.35        # replan once less than this share of the goal's area is still unsearched (vs. when chosen)
TALL_VEGETATION = 25     # metres: crossing trees this tall is worth a note in the dialogue
DETOUR_RATIO = 1.3       # a route this much longer than straight is a detour worth explaining
NEAR_GOAL = 3            # tiles: this close, a stale goal is finished anyway (turning costs more)

# Searching under the canopy (see Simulation._worth_going_under): the drone drops down through a
# clearing, flies slowly between the trunks where it can see the forest floor, and climbs back
# out through a clearing. Only ever through clearings, so it never passes through the crowns.
DIVE_MAX_POD = 0.55      # worth it only where one look from above spots a person less often than this
DIVE_GAIN = 1.5          # ...and a look from below the branches is at least this many times better
DIVE_MIN_FOREST = 0.6    # share of the goal's 5 x 5 area that must be woods tall enough to fly under
DIVE_MAX_ENTRY = 6       # low-flight steps from the goal to the clearing it drops in through, at most
DIVE_MIN_BATTERY = 35    # percent: below this it stays up (low flight is slow)
DIVE_MIN_MASS = 0.06     # the 5 x 5 woods around the goal must still hold this share of the probability
STAY_LOW_RANGE = 10      # under the trees, the next goal is flown to low if it's this close (low steps)
EXIT_SEARCH = 40         # low-flight steps searched for a clearing to climb out through

class Drone:
    def __init__(self, pos: tuple):
        self.pos = pos
        self.route = None   # Rover flying the current leg, or None while hovering
        self.angle = HEADING_ANGLES["S"]   # drawn facing, in degrees; turns smoothly toward the heading
        self.speed = 0.0         # tiles per second right now (speeds up and brakes smoothly)
        self.idle_time = 0.0     # seconds hovering with no route
        self.altitude = 0.0      # metres above lake level
        self.ground = 0.0        # metres above lake level of the ground below
        self.hold = False        # hovering in a clearing to climb out before an order can be flown

    @property
    def moving(self) -> bool:
        return self.route is not None or self.hold

    @property
    def height_above_ground(self) -> float:
        return self.altitude - self.ground


class Simulation:
    def __init__(self, width: int = MAP_WIDTH, height: int = MAP_HEIGHT,
                 start: tuple = (0, 0), speed: float = DRONE_SPEED,
                 seed=None, log=print, acceleration: float = DRONE_ACCELERATION,
                 battery_capacity: float = BATTERY_CAPACITY, landscape: dict = None,
                 config: SimConfig = None, terrain: TerrainMap = None):
        """
        Args:
            width, height: Map size in tiles.
            start: Drone start tile (x, y).
            speed: Drone cruising speed in tiles per second.
            acceleration: Tiles per second per second for speeding up and braking
                (None: full speed instantly).
            battery_capacity: Seconds the drone can hover on a full charge.
            seed: Optional seed so the same map and objects can be reproduced.
            log: Function used for event messages (print by default).
            landscape: Optional setup-screen choices for the map, e.g.
                {"cover": "PLAINS", "fields": False, "trails": True} (see world.TerrainMap).
            config: This drone's settings (battery, ceiling, launch point, strategy, ...).
                Without one, a SimConfig is made from speed, acceleration and battery_capacity.
            terrain: Optional map to fly over instead of generating one (it is copied, never
                shared), e.g. so a cloned simulation searches exactly the same map.
        """
        if config is None:
            config = SimConfig(battery_capacity=battery_capacity, speed=speed, acceleration=acceleration)
        else:
            config = config.copy()   # our own copy: changing it never touches another simulation
        self.config = config
        self.seed = seed
        self.rng = random.Random(seed)
        # Chance-based detection draws from its own generator, so it never changes the map
        # or where the person is placed (same seed, same scenario).
        self.detect_rng = random.Random(f"{seed}-detection") if seed is not None else random.Random()
        self.landscape = dict(landscape or {})
        self.weather = "CLEAR"       # CLEAR, RAIN, FOG or NIGHT: chosen on the setup screen, W changes it
        terrain_seed = self.rng.randrange(2**32)
        if terrain is not None:
            self.terrain = terrain.copy()
        else:
            self.terrain = TerrainMap(width, height, seed=terrain_seed, **self.landscape)
        self._apply_flight_limits()
        self.start = start
        self.terrain.open_start(start)   # now, so the map doesn't change (and redraw) after the LKP click
        self.drone = Drone(start)
        self.speed = config.speed
        self.acceleration = config.acceleration
        self.log = log
        self.dialogue = Dialogue()
        self.strategy = make_strategy(config.strategy)
        self.belief = None           # BeliefMap: where the person probably is, kept up to date
        self.expected_pod = None     # [y, x] chance one pass near a tile spots someone there
        self.goal = None             # strategies.Goal the drone is exploring toward, or None
        self.replans = 0             # times the drone changed its plan on its own
        self.replan_reasons = Counter()
        self.collisions_prevented = 0   # steps refused because they'd enter an obstacle (should stay 0)
        self.operator_actions = 0
        self.distance_flown = 0.0    # tiles
        self.found_time = None       # mission seconds when the person was found
        self._next_replan_check = 0.0
        self._operator_changed = False
        self._force_replan = None    # reason to replan at the next check (e.g. new obstacles)
        self.scenario = Scenario(seed=seed, width=width, height=height, landscape=dict(self.landscape))
        self.targets = []
        self.current_target = None
        self.area_tiles = set()   # tiles queued from search boxes (skipped once the camera covers them)
        self.paused = False   # set by the pause button in game.py
        self.lkp = None
        self.person_type = "TOURIST"
        self.setup_person_type = self.person_type
        self.elapsed_minutes = 60
        self.setup_elapsed_hours = 1.0
        self.grid = None
        self.mission = None
        self.probability_map = None
        self.battery = Battery(self.config.battery_capacity)
        self.home_routes = {}        # tile -> (distance home in tiles, metres climbed on the way)
        self.returning_home = False  # low battery: flying back to the start tile
        self.landed = False          # person found, then the drone flew home and landed
        self.outcome = None          # how the mission ended (OUTCOME_*), None while running
        self.elapsed = 0.0           # seconds of mission time (stops when paused or once the mission ends)
        self.look_at = None          # mountain tile to turn and look at once the drone arrives beside it
        self.mission_summary = None  # frozen snapshot shown by the sidebar after mission end
        self.traveled_path = []      # every tile the drone entered during the mission
        self.notice = None           # short message for the operator, shown over the map
        self.notice_until = 0.0      # time.monotonic() when the notice goes away
        self._reachable = None       # (map key, tiles the drone can fly to): see _reachable_tiles
        self._low_grid_cache = None  # (map key, Grid) of where the drone can fly low
        self._reset_canopy()
        self.dives = 0               # times the drone went under the canopy this mission
        self.time_under_canopy = 0.0

    def _reset_canopy(self):
        """Back to flying above the trees (no dive planned or under way)."""
        self.canopy_phase = None     # None, "approach", "descending", "under", "exiting" or "climbing"
        self._dive_entry = None      # clearing the drone drops into
        self._dive_goal = None       # tile it searches toward under the trees
        self._exit_tile = None       # clearing it climbs out of
        self._after_climb = None     # (tile, stops_there): the flight to make once it's back up
        self._route_grid = None      # the grid the current route was planned on
        if getattr(self, "drone", None) is not None:
            self.drone.hold = False

    @property
    def flying_low(self) -> bool:
        """True while the drone is down at the trees' level (dropping in, under them, or climbing out)."""
        return self.canopy_phase in ("descending", "under", "exiting", "climbing")

    @property
    def under_canopy(self) -> bool:
        """True while it flies low between the trunks (looking sideways, not down through the crowns)."""
        return self.canopy_phase in ("under", "exiting")

    def canopy_cover(self) -> float:
        """0 (open sky) to 1 (deep under the crowns): how hidden the drone is from above, for drawing."""
        if not self.flying_low:
            return 0.0
        return self.terrain.canopy_over(self.drone_draw_pos(), self.drone.altitude)

    # --- Settings ---

    @property
    def battery_capacity(self) -> float:
        return self.config.battery_capacity

    @battery_capacity.setter
    def battery_capacity(self, seconds: float):
        self.config.battery_capacity = seconds

    def _apply_flight_limits(self):
        """Give the map this drone's ceiling and clearances (they decide which tiles are obstacles)."""
        self.terrain.max_altitude = self.config.max_altitude
        self.terrain.min_clearance = self.config.min_clearance
        self.terrain.cruise_height = self.config.cruise_height

    @property
    def started(self) -> bool:
        """True once mission time has run (settings like the battery are then fixed)."""
        return self.mission is not None and self.elapsed > 0

    def think(self, category: str, text: str, key: str = None, cooldown: float = 0.0):
        """Add a note to the drone's internal dialogue (also logged)."""
        if self.dialogue.say(self.elapsed, category, text, key=key, cooldown=cooldown):
            self.log(f"[{category}] {text}")

    def set_battery_minutes(self, minutes: float) -> tuple:
        """
        Operator set the battery capacity (before the mission starts). Returns (ok, message).
        The drone starts fully charged with the new capacity.
        """
        if self.started:
            return False, "Battery can only be changed before the mission starts."
        minutes = clamp_battery_minutes(minutes)
        self.config.battery_capacity = minutes * 60.0
        self.battery = Battery(self.config.battery_capacity)
        return True, f"Battery set to {minutes:g} minutes."

    def set_strategy(self, key: str) -> tuple:
        """Operator picked a search strategy. Returns (ok, message)."""
        if key not in STRATEGIES:
            return False, f"Unknown strategy {key!r}."
        if key == self.config.strategy:
            return True, ""
        self.config.strategy = key
        self.strategy = make_strategy(key)
        if self.mission is not None and self.goal is not None and self.outcome is None:
            self._force_replan = f"search strategy changed to {STRATEGIES[key]}"
        self.think(PLAN, f"Search strategy is now {STRATEGIES[key]}.")
        return True, f"Strategy: {STRATEGIES[key]}"

    def set_max_altitude(self, metres: float) -> tuple:
        """
        Operator changed the highest the drone may fly. Returns (ok, message).

        Tiles whose ground plus vegetation (plus the clearance) would need more become
        obstacles. Refused if that would put the drone (or the tile it's moving into, or a
        corner it's clipping) inside an obstacle, or cut it off from its launch point.
        """
        metres = clamp_max_altitude(metres)
        old = self.terrain.max_altitude
        if metres == old:
            return True, ""
        before = self.terrain.blocked_mask() if self.grid is not None else None
        self.terrain.max_altitude = metres
        problem = self._altitude_problem()
        if problem:
            self.terrain.max_altitude = old
            self.show_notice(f"Can't set {metres:.0f} m: {problem}")
            self.think(OBSTACLE, f"Refused a {metres:.0f} m ceiling: {problem}.")
            return False, problem
        self.config.max_altitude = metres
        self._reachable = None
        if self.grid is not None:
            blocked = self.terrain.blocked_mask()
            self.grid.grid[:] = blocked.astype(int)      # in place: routes being flown see it at once
            if self._low_grid_cache is not None:
                self._low_grid()                         # same for the low-flight grid
            self.home_routes = routes_home(
                self.grid, self.start, math.sqrt(2) if EQUAL_SPEED_ALL_DIRECTIONS else 1.0,
                altitude=self.terrain.flight_altitude)
            self.unreachable = set()
            self.coverage_done = False
            added = int((blocked & ~before).sum())
            removed = int((before & ~blocked).sum())
            if added:
                self.think(OBSTACLE, f"Ceiling lowered to {metres:.0f} m: {added} more tiles of high ground "
                                     f"and tall trees are now obstacles. Replanning around them.")
                self._force_replan = "the new ceiling turned tiles on or near the route into obstacles"
            elif removed:
                self.think(OBSTACLE, f"Ceiling raised to {metres:.0f} m: {removed} tiles can now be flown over.")
                self._force_replan = "the new ceiling opened up shorter routes"
            else:
                self.think(OBSTACLE, f"Ceiling set to {metres:.0f} m (no change to where the drone can fly).")
        if self.drone is not None:
            self.drone.altitude = min(self.drone.altitude, metres)
        return True, f"Ceiling set to {metres:.0f} m."

    def _altitude_problem(self) -> str:
        """With the map's current ceiling: why the drone couldn't safely carry on ("" if fine)."""
        t = self.terrain
        if self.mission is None:         # still in setup: the drone isn't anywhere yet
            launch = self.config.launch
            if launch is not None and t.is_blocked(launch):
                return f"the chosen launch point would be inside {t.blocked_by(launch)}"
            return ""
        if t.is_blocked(self.drone.pos):
            return f"the drone is over {t.blocked_by(self.drone.pos)}"
        if t.is_blocked(self.start):
            return f"its launch point would be inside {t.blocked_by(self.start)}"
        route = self.drone.route
        if route is not None and route.next_cell is not None and not t.safe_step(self.drone.pos, route.next_cell):
            return f"the drone is flying into {t.blocked_by(route.next_cell) or 'the corner of an obstacle'}"
        if self.start not in t.reachable_from(self.drone.pos):
            return "it would cut the drone off from its launch point"
        return ""

    def set_launch(self, tile) -> tuple:
        """
        Operator picked where the drone launches from (before the mission). None: launch at the
        last known position. Returns (ok, message). The tile must not be an obstacle, and must
        open onto a big enough part of the map to search.
        """
        if tile is None:
            self.config.launch = None
            return True, "The drone will launch from the last known position."
        if self.mission is not None and self.started:
            return False, "The launch point can only be changed before the mission starts."
        if not self.terrain.in_bounds(tile):
            return False, f"{tile} is off the map."
        if self.terrain.is_blocked(tile):
            return False, f"Can't launch at {tile}: it's {self.terrain.blocked_by(tile)}, above the ceiling."
        blocked = self.terrain.blocked_mask()
        open_count = int((~blocked).sum())
        if len(self.terrain.reachable_from(tile, blocked)) < MIN_START_AREA_SHARE * open_count:
            return False, f"Can't launch at {tile}: it's walled in by obstacles."
        self.config.launch = tuple(tile)
        if self.mission is not None:           # mission ready but not started: move the drone there
            self.post_lkp_setup(self.lkp, objects=dict(self.mission.objects))
        return True, f"Launch point set to {tile}."

    # --- Mission setup ---

    def new_mission(self, objects: dict = None):
        """
        Build the nav grid, place objects, and start a fresh search on the current map.

        Args:
            objects: Optional dict mapping (x, y) to object type. Placed randomly if None.
        """
        self.terrain.open_start(self.drone.pos)   # never start on a mountain or walled in
        self.drone.route = None
        self.targets = []
        self.current_target = None
        self.area_tiles = set()
        self.coverage_done = False
        self.unreachable = set()   # tiles autonomous search could not reach
        self.look_at = None
        self._reset_canopy()
        self.dives = 0
        self.time_under_canopy = 0.0

        self._apply_flight_limits()
        self.grid = self.terrain.to_nav_grid()
        self.battery = Battery(self.battery_capacity)   # every mission starts fully charged
        self.dialogue = Dialogue()
        self.strategy = make_strategy(self.config.strategy)
        self.goal = None
        self.replans = 0
        self.replan_reasons = Counter()
        self.collisions_prevented = 0
        self.operator_actions = 0
        self.distance_flown = 0.0
        self.found_time = None
        self._next_replan_check = 0.0
        self._operator_changed = False
        self._force_replan = None
        self.returning_home = False
        self.landed = False
        self.outcome = None
        self.elapsed = 0.0
        self.mission_summary = None
        self.traveled_path = [self.drone.pos]
        self.home_routes = routes_home(
            self.grid, self.start, math.sqrt(2) if EQUAL_SPEED_ALL_DIRECTIONS else 1.0,
            altitude=self.terrain.flight_altitude)
        terrain = self.terrain
        # Only where the drone can fly to, or the person could never be found. The drone can
        # fly over ordinary mountain tiles, so only the peaks (and anything cut off by them) are left out.
        visible = terrain.reachable_from(self.drone.pos)
        if objects is None:
            # Pick who is missing first: their profile decides where they are likely to be,
            # and the operator (and so the drone) knows it, like a real lost-person profile.
            kind = self.person_type if self.person_type in PERSON_TYPE_WEIGHTS else self.rng.choice(sorted(PERSON_TYPE_WEIGHTS))
            # The weather when the mission starts decides where they went (sheltering in rain, and so on).
            spawn = person_spawn_map(terrain.terrain, terrain.elevation, self.lkp, kind, self.setup_elapsed_hours,
                                     weather=self.weather)
            counts = {kind: 1, **{t: n for t, n in object_counts(terrain.width, terrain.height).items()
                                  if not is_person(t)}}
            cut_off = [(x, y) for y in range(terrain.height) for x in range(terrain.width)
                       if (x, y) not in visible]
            near_start = [(x, y) for y in range(terrain.height) for x in range(terrain.width)
                          if max(abs(x - self.drone.pos[0]), abs(y - self.drone.pos[1])) <= START_CLEAR_RADIUS]
            if len(visible) - len(set(near_start) & visible) < 4 * sum(counts.values()):
                near_start = [self.drone.pos]   # tiny map: only keep the launch tile itself free
            objects = place_objects(terrain.terrain, counts, exclude=near_start + cut_off,
                                    seed=self.rng.randrange(2**32), people_on_mountains=True,
                                    spawn_map=lambda _: spawn)
        else:
            kind = next((t for t in objects.values() if t in PERSON_TYPE_WEIGHTS), None)
            spawn = (person_spawn_map(terrain.terrain, terrain.elevation, self.lkp, kind, self.setup_elapsed_hours,
                                      weather=self.weather)
                     if kind else None)
        # The map the drone searches by and the operator sees: this kind of person's own
        # map when known, else the general one.
        if spawn is not None:
            self.probability_map = normalize([[w if (x, y) in visible else 0.0
                                               for x, w in enumerate(row)]
                                              for y, row in enumerate(spawn)])
        else:
            self.probability_map = build_probability_map(terrain.terrain, terrain.elevation, self.lkp,
                                                         weather=self.weather)
        # The live belief starts from that map and is updated by every look and operator input.
        allowed = np.zeros((terrain.height, terrain.width), dtype=bool)
        if visible:
            vx, vy = zip(*visible)
            allowed[list(vy), list(vx)] = True
        self.belief = BeliefMap(self.probability_map, allowed=allowed)
        self._update_expected_pod()
        stochastic = self.config.detection == "stochastic"
        self.mission = Mission(self.terrain.terrain, objects, probability=self.belief,
                               weather=self.weather, rng=self.detect_rng if stochastic else None)
        self.scenario = self.scenario.copy(weather=self.weather, lkp=self.lkp, person_type=self.person_type,
                                           elapsed_hours=self.setup_elapsed_hours,
                                           objects=dict(objects))
        self._reachable = None
        self.log(f"Weather: {self._weather_note()}")
        behavior = weather_behavior(self.weather)["note"]
        if behavior:
            self.log(f"Weather: {behavior[0].upper()}{behavior[1:]}, so the search looks there first.")

        self.drone.angle = HEADING_ANGLES[self.mission.heading]   # new mission: face the start heading
        self.drone.speed = 0.0
        self._update_altitude(None)
        top = self.belief.p.max() if self.belief.p.size else 0.0
        self.think(PLAN, f"Mission ready: launching from {self.start}, ceiling {self.terrain.max_altitude:.0f} m, "
                         f"{self.config.battery_minutes:g} min battery, {STRATEGIES.get(self.config.strategy)} search. "
                         f"Most likely tile holds {top:.1%} of the probability.")
        self._handle_action(self.mission.look(self.drone.pos))

    def mountain_edge(self, reachable: set) -> set:
        """Mountain tiles right next to tiles the drone can fly to."""
        edge = set()
        for x, y in reachable:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (x + dx, y + dy)
                    if self.terrain.in_bounds(n) and self.terrain.is_blocked(n):
                        edge.add(n)
        return edge

    def _lookout_for(self, poi: tuple):
        """
        Tile to fly to for a close look at poi: poi itself, or, if it is on a
        mountain the drone can't fly over, the reachable tile next to it nearest
        the drone. None if there is no such tile.
        """
        x, y = poi
        if not self.terrain.is_blocked(poi):
            return poi
        around = [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                  if (dx or dy) and (x + dx, y + dy) in self.home_routes]
        if not around:
            return None
        here = self.drone.pos
        return min(around, key=lambda t: max(abs(t[0] - here[0]), abs(t[1] - here[1])))

    def regenerate(self):
        """Generate a new random map and start a new mission on it."""
        self.terrain.randomize()
        self.terrain.open_start(self.start)
        self.drone.pos = self.start
        self.drone.route = None
        self.drone.speed = 0.0
        self.targets = []
        self.current_target = None
        self.area_tiles = set()
        self.lkp = None
        self.person_type = "TOURIST"
        self.setup_person_type = self.person_type
        self.elapsed_minutes = 60
        self.setup_elapsed_hours = 1.0
        self.probability_map = None
        self.mission = None
        self.mission_summary = None
        self.outcome = None
        self.returning_home = False
        self.landed = False
        self.elapsed = 0.0
        self.traveled_path = []
        self.belief = None
        self.goal = None
        self.dialogue = Dialogue()
        self.config.launch = None    # the old launch point may not suit the new map
        self._reachable = None
        self._reset_canopy()

    def post_lkp_setup(self, lkp, person_type=None, elapsed_minutes=None, elapsed_hours=None,
                       objects: dict = None):
        self.lkp = lkp
        if person_type in PERSON_TYPE_WEIGHTS:
            self.person_type = person_type
            self.setup_person_type = person_type
        if elapsed_hours is not None:
            self.elapsed_minutes = max(0, round(float(elapsed_hours) * 60))
            self.setup_elapsed_hours = max(0.0, float(elapsed_hours))
        elif elapsed_minutes is not None:
            self.elapsed_minutes = max(0, int(elapsed_minutes))
            self.setup_elapsed_hours = self.elapsed_minutes / 60.0
        # The drone launches from the operator's launch point if one was picked, else from the
        # last known position (or the nearest tile it can start on); that's also "home".
        self._apply_flight_limits()
        launch = self.config.launch
        if launch is not None and self.terrain.in_bounds(launch) and not self.terrain.is_blocked(launch):
            self.start = tuple(launch)
        else:
            self.start = self._start_tile_near(lkp)
        self.drone.pos = self.start
        self.drone.route = None
        self.drone.speed = 0.0
        self.new_mission(objects)

    def _start_tile_near(self, tile: tuple) -> tuple:
        """
        tile itself, or if the drone can't start there (a mountain peak, or a pocket cut
        off by peaks), the nearest tile in the main open area.
        """
        terrain = self.terrain
        blocked = terrain.blocked_mask()
        open_tiles = [(x, y) for y in range(terrain.height) for x in range(terrain.width)
                      if not blocked[y][x]]
        enough = MIN_START_AREA_SHARE * len(open_tiles)
        by_distance = sorted(open_tiles, key=lambda t: (t[0] - tile[0]) ** 2 + (t[1] - tile[1]) ** 2)
        checked = set()
        for candidate in by_distance:
            if candidate in checked:
                continue
            area = terrain.reachable_from(candidate, blocked)
            if len(area) >= enough:
                return candidate
            checked |= area          # the whole pocket is too small: skip the rest of it
        return tile

    # --- Operator input ---
    

    def clear_targets(self):
        self.targets = []
        self.current_target = None
        self.area_tiles = set()

    def search_box(self, corner_a: tuple, corner_b: tuple):
        """
        Operator dragged a search box. Queue its tiles in back-and-forth lanes,
        starting from the corner nearest the drone. Tiles the drone's camera has
        already covered are skipped, now and while the box is being searched.
        """
        if self.mission is None or not self._accepting_orders():
            return
        tiles = box_tiles(corner_a, corner_b, self.drone.pos)
        self.area_tiles.update(tiles)
        tiles = [t for t in tiles if t not in self.mission.searched]
        if not tiles:
            self.log("Search box already covered.")
            return
        self.push_target(tiles)

    def _drop_covered_area_targets(self):
        """Remove queued search-box tiles the camera has already covered."""
        self.targets = [t for t in self.targets
                        if t not in self.area_tiles or t not in self.mission.searched]

    def _skip_covered_target(self) -> bool:
        """
        The drone is flying to a search-box tile its camera just covered:
        move on to the next box tile instead of finishing the trip.
        Returns True if the drone was redirected.
        """
        target = self.current_target
        if (target is None or target not in self.area_tiles
                or target not in self.mission.searched
                or self.mission.operator_target != target):
            return False
        self.drone.route = None
        self.mission.operator_target = None
        self._next_target()   # next box tile, or finish the box and resume investigations
        return True


    def push_target(self, tiles: list[tuple]):
        """
        Operator picked one tile or an area. The new tiles are visited first, in
        order, then the interrupted target, then the rest of the backlog.
        """
        tiles = [t for t in tiles if t is not None]
        if not tiles or self.mission is None or not self._accepting_orders():
            return
        if len(tiles) == 1:                  # one clicked tile: a peak becomes the nearest tile it can reach
            tiles = [self._reachable_destination(tiles[0])]
            if tiles[0] is None:
                return
        if tiles == [self.current_target]:   # clicked the tile it's already flying to: nothing new
            return
        interrupted = ([self.current_target]
                       if self.current_target is not None and self.current_target not in tiles else [])
        # Each tile is queued once: clicking a queued tile again moves it up instead of adding a copy.
        new = set(tiles) | set(interrupted)
        earlier = [t for t in self.targets if t not in new]
        self.targets = tiles[1:] + interrupted + earlier
        self.current_target = tiles[0]
        self.send_drone(self.current_target)

    # --- Operator guidance: the probability map ---

    def tool_tiles(self, center: tuple, radius: int = 0, corner: tuple = None) -> list:
        """Tiles a map tool touches: a disc of radius around center, or the box center..corner."""
        if corner is not None:
            x0, x1 = sorted((center[0], corner[0]))
            y0, y1 = sorted((center[1], corner[1]))
            tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        else:
            cx, cy = center
            tiles = [(cx + dx, cy + dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
                     if dx * dx + dy * dy <= radius * radius + radius]
        return [t for t in tiles if self.terrain.in_bounds(t)]

    def _guidance_ready(self) -> bool:
        if self.belief is None or self.mission is None:
            self.show_notice("Pick the last known position first.")
            return False
        if self.mission_summary is not None:
            return False
        return True

    @staticmethod
    def _where(tiles: list) -> str:
        if len(tiles) == 1:
            return str(tiles[0])
        xs = [x for x, _ in tiles]
        ys = [y for _, y in tiles]
        return f"{len(tiles)} tiles around ({round(sum(xs) / len(xs))}, {round(sum(ys) / len(ys))})"

    def boost_area(self, tiles: list, factor: float = BOOST_FACTOR) -> bool:
        """
        Operator thinks the person is likelier here: multiply the area's probability by factor
        (below 1 makes it less likely). The drone isn't sent there; its search re-weighs the
        whole map and goes there if and when that's the best next move.
        """
        if not tiles or not self._guidance_ready():
            return False
        before = self.belief.area_mass(tiles)
        after = self.belief.boost(tiles, factor)
        self.operator_actions += 1
        word = "boosted" if factor >= 1 else "lowered"
        self.think(OPERATOR, f"Operator {word} {self._where(tiles)}: that area now holds {after:.1%} "
                             f"of the probability (was {before:.1%}).")
        self._operator_changed = True
        self._check_replan(now=True)
        return True

    def set_area_probability(self, tiles: list, value: float) -> bool:
        """Operator set an exact probability (share of the total, e.g. 0.05) for each tile of an area."""
        if not tiles or not self._guidance_ready():
            return False
        before = self.belief.area_mass(tiles)
        got = self.belief.set_probability(tiles, value)
        self.operator_actions += 1
        self.think(OPERATOR, f"Operator set {self._where(tiles)} to {got:.1%} each "
                             f"(area now {self.belief.area_mass(tiles):.1%}, was {before:.1%}).")
        self._operator_changed = True
        self._check_replan(now=True)
        return True

    def exclude_area(self, tiles: list) -> bool:
        """Operator ruled an area out: its probability is 0 and the drone never searches there."""
        if not tiles or not self._guidance_ready():
            return False
        before = self.belief.area_mass(tiles)
        self.belief.exclude(tiles)
        self.operator_actions += 1
        self.think(OPERATOR, f"Operator excluded {self._where(tiles)}: removed {before:.1%} of the probability "
                             f"and won't search there.")
        self._operator_changed = True
        if self.goal is not None and self.belief.excluded[self.goal.tile[1], self.goal.tile[0]]:
            self._force_replan = "the operator excluded the area it was heading to"
        self._check_replan(now=True)
        return True

    def include_area(self, tiles: list) -> bool:
        """Undo an exclusion."""
        if not tiles or not self._guidance_ready():
            return False
        self.belief.include(tiles)
        self.operator_actions += 1
        self.think(OPERATOR, f"Operator put {self._where(tiles)} back in the search "
                             f"({self.belief.area_mass(tiles):.1%} of the probability).")
        self._operator_changed = True
        self._check_replan(now=True)
        return True

    def _update_expected_pod(self):
        """
        How likely one pass near each tile is to spot a person on it, as [y, x] (what the
        probability strategy weighs goals by): the weather's clarity and what grows there.
        """
        _, clarity = weather_effects(self.weather)
        codes = self.terrain.terrain
        if self.config.detection == "stochastic":
            self.expected_pod = np.array([[detection_probability(100 * clarity, cover_factor(code)) for code in row]
                                          for row in codes])
        else:
            self.expected_pod = np.full((self.terrain.height, self.terrain.width), 0.98)

    def set_weather(self, weather: str):
        """Change the weather (also during a mission: the drone sees as well as the weather lets it)."""
        changed = weather != self.weather
        self.weather = weather
        if self.belief is not None:
            self._update_expected_pod()
        if self.mission is not None and hasattr(self.mission, "set_weather"):
            self.mission.set_weather(weather)
            if changed and self.outcome is None:
                self.log(f"Weather changed to {self._weather_note()}")

    def _weather_note(self) -> str:
        """The weather and what it does to the search, for the log."""
        depth, clarity = weather_effects(self.weather)
        return f"{weather_label(self.weather)} (the camera sees {depth} tiles, at {clarity:.0%} visibility)"

    def reachable_tiles(self) -> set:
        """Tiles the drone can fly to from where it is."""
        return self._reachable_tiles()

    def _reachable_tiles(self) -> set:
        """Tiles the drone can fly to from where it is (worked out again only when the map changes)."""
        key = (self.terrain.version, id(self.terrain.terrain), self.terrain.max_altitude)
        if self._reachable is None or self._reachable[0] != key or self.drone.pos not in self._reachable[1]:
            self._reachable = (key, self.terrain.reachable_from(self.drone.pos))
        return self._reachable[1]

    def _reachable_destination(self, tile: tuple):
        """
        tile if the drone can fly there. If not (a peak too high to fly over, or ground walled
        in by peaks), the nearest tile it can reach instead, and a notice for the operator.
        None if tile is off the map.
        """
        if not self.terrain.in_bounds(tile):
            return None
        reachable = self._reachable_tiles()
        if tile in reachable:
            return tile
        here = self.drone.pos
        nearest = min(reachable, key=lambda t: ((t[0] - tile[0]) ** 2 + (t[1] - tile[1]) ** 2,
                                                (t[0] - here[0]) ** 2 + (t[1] - here[1]) ** 2))
        if self.terrain.is_blocked(tile):
            reason = f"Drone can't fly over that: {self.terrain.blocked_by(tile)} is above its ceiling."
        else:
            reason = "Drone can't reach that area (walled in by peaks)."
        self.show_notice(f"{reason} Rerouting to the nearest spot {nearest}.")
        self.log(f"{tile} can't be reached. Rerouting to the nearest reachable tile {nearest}.")
        return nearest

    def show_notice(self, text: str):
        """Put a short message for the operator over the map for NOTICE_SECONDS."""
        self.notice = text
        self.notice_until = time.monotonic() + NOTICE_SECONDS

    def current_notice(self):
        """(text, seconds left) of the message to show now, or None."""
        left = self.notice_until - time.monotonic()
        return (self.notice, left) if self.notice and left > 0 else None

    def send_drone(self, tile: tuple):
        """Operator picked a destination tile."""
        if not self.terrain.in_bounds(tile):
            return
        self.log(f"Destination selected: {tile}")
        self.mission.operator_go(tile)
        if not self._fly_to(tile, stops_there=True):
            self.log(f"{tile} is unreachable on this map. Try a different destination.")
            self._handle_action(self.mission.operator_failed())
        elif not self.drone.moving:   # picked the drone's own tile
            self._handle_action(self.mission.on_arrival(self.drone.pos))


    def _next_target(self)->bool:
        """
        Fly to the next queued operator target. Search-box tiles that can't be
        reached are skipped without interrupting the box. When the last box tile
        is done, paused investigations resume (those inside the box first).
        """
        self._drop_covered_area_targets()
        box_active = bool(self.area_tiles)
        while self.targets:
            tile = self.targets.pop(0)
            self.current_target = tile
            if tile not in self.area_tiles:
                self.send_drone(tile)
                return True
            if self._send_area_target(tile):
                return True
        self.current_target = None
        if box_active:
            self._finish_box()
        return False

    def _send_area_target(self, tile: tuple) -> bool:
        """
        Fly to a search-box tile. Unlike send_drone, failing here doesn't resume
        investigations, so the drone stays on the box. Returns True if flying.
        """
        if not self.terrain.in_bounds(tile):
            return False
        self.mission.operator_go(tile)
        if self._fly_to(tile) and self.drone.moving:
            return True
        self.mission.operator_target = None   # unreachable, or already there: next tile
        return False

    def _finish_box(self):
        """The search box is done: resume paused investigations, inside the box first."""
        box = self.area_tiles
        self.area_tiles = set()
        self.mission.queue.sort(key=lambda poi: poi not in box)
        self.log("Search box finished.")
        self._handle_action(self.mission.start_next())

    def _continue_operator_queue(self) -> bool:
        """
        The drone reached an operator target. If more operator targets are queued
        (e.g. the rest of a search box), go straight to the next one instead of
        resuming investigations. Returns True if it handled the arrival.
        """
        if self.mission.operator_target != self.drone.pos or not self.targets:
            return False
        self.mission.operator_target = None
        if not self._next_target():
            self._handle_action(self.mission.start_next())
        return True

    def update(self, dt: float):
        """Advance the simulation by dt seconds."""
        if self.mission is None:   # still waiting for the last known position
            return
        if self.mission_summary is not None:
            return
        if self.outcome in BATTERY_OUTCOMES or self.landed:   # landed or went down: nothing moves
            return
        if self.outcome is None and dt > 0:   # the clock stops once the person is found
            self.elapsed += dt
        altitude_before = self.drone.altitude
        self.mission.under_canopy = self.under_canopy
        self._update_route(dt)
        self._check_replan()
        self._turn(dt)
        self._track_rest(dt)
        self._update_altitude(dt)
        self._update_canopy(dt)
        self._update_battery(dt, self.drone.altitude - altitude_before)

    # --- Battery ---

    @property
    def mission_over(self) -> bool:
        return self.outcome is not None

    def tiles_home(self) -> float:
        """Flying distance in tiles from the drone's tile back to the start tile."""
        return self.home_routes.get(self.drone.pos, (0.0, 0.0))[0]

    def climb_home(self) -> float:
        """Metres the drone has to climb on its way back to the start tile."""
        return self.home_routes.get(self.drone.pos, (0.0, 0.0))[1]

    def _update_battery(self, dt: float, climb: float):
        """Drain the battery, and fly home once the charge left is only just enough."""
        if self.outcome in BATTERY_OUTCOMES or self.landed or dt <= 0:
            return   # on the ground: nothing to drain (it keeps draining after the person is found)
        self.battery.drain(dt, self.drone.speed / self.speed, climb)
        if self.battery.empty:
            self.end_mission(OUTCOME_BATTERY_DEPLETED,
                             f"Battery empty: the drone went down at {self.drone.pos}.")
        elif not self.returning_home and self.battery.must_return(
                self.tiles_home(), self.climb_home(), self.speed):
            self._return_home()

    def _return_home(self):
        """Low battery: drop the search and fly straight back to the start tile."""
        self.returning_home = True
        self.goal = None
        self.log(f"Low battery ({self.battery.percent:.0f}%): returning home.")
        self.think(BATTERY, f"Battery at {self.battery.percent:.0f}%: only just enough left to fly the "
                            f"{self.tiles_home():.0f} tiles home with the reserve, so the search stops here.")
        self.clear_targets()
        if self.outcome is None:   # still searching: stop the search on the way home
            self.mission.interrupt()
            self.mission.operator_go(self.start)   # the mission queues new unknowns instead of chasing them
        if self.drone.pos == self.start:
            self._land_home()
        elif not self._fly_to(self.start, stops_there=True):
            self.log("Can't find a way home.")

    def end_mission(self, outcome: str, message: str):
        """
        The mission is over: record how it ended (an OUTCOME_* value) and stop the drone.
        Other end conditions (e.g. a time limit) can call this with their own outcome.
        """
        self.outcome = outcome
        self.returning_home = False
        self.goal = None
        self.drone.route = None
        self.drone.speed = 0.0
        self.clear_targets()
        self._capture_mission_summary()
        self.log(message)

    def _capture_mission_summary(self):
        """Freeze mission statistics at the moment the mission result is known."""
        if self.mission_summary is not None:
            return
        battery_consumed = 100.0 - self.battery.percent
        percent_scanned = getattr(self.mission, "percent_searched", 0.0)
        success = self.outcome == OUTCOME_FOUND
        found_at = next((pos for pos, kind in self.mission.objects.items() if is_person(kind)), None)
        if self.outcome in BATTERY_OUTCOMES:
            reason = "battery died"
        elif self.outcome == OUTCOME_ABORTED:
            reason = "mission aborted"
        else:
            reason = None
        self.mission_summary = {
            "person_type": self.person_label() or PERSON_LABELS.get(self.person_type, "Person"),
            "weather": weather_label(self.weather),
            "found_at": found_at if success else None,   # the person's tile, only when they were found
            "battery_consumed": round(max(0.0, battery_consumed), 1),
            "time_elapsed": self.elapsed,
            "tiles_checked": len(self.mission.searched),
            "percent_tiles_scanned": round(max(0.0, percent_scanned), 1),
            "result": "MISSION SUCCESS" if success else "MISSION FAILURE",
            "reason": reason,
            "traveled_path": list(self.traveled_path),
            "replans": self.replans,
            "probability_cleared": round(100 * (self.belief.probability_of_success if self.belief else 0.0), 1),
        }

    def _land_home(self):
        """Back at the start tile on a low battery: land."""
        if self.outcome == OUTCOME_FOUND:   # person already found: just park the drone, it's still a success
            self.returning_home = False
            self.landed = True
            self.drone.route = None
            self.drone.speed = 0.0
            self.log("Landed at home after finding the person.")
        else:
            self.end_mission(OUTCOME_LOW_BATTERY, "Landed at home with a low battery.")

    def _accepting_orders(self) -> bool:
        if (self.mission_summary is not None or self.returning_home or self.landed
                or self.outcome in BATTERY_OUTCOMES):
            self.log("Not accepting new targets: the drone is returning home or has landed.")
            return False
        return True

    def _track_rest(self, dt: float):
        """A drone hovering for REST_TIME has stopped, so its next flight starts from 0."""
        if self.drone.route is None:
            self.drone.idle_time += dt
            if self.drone.idle_time >= REST_TIME:
                self.drone.speed = 0.0
        else:
            self.drone.idle_time = 0.0
            self.drone.speed = self.drone.route.velocity

    def _update_altitude(self, dt):
        """
        Fly CRUISE_HEIGHT above the highest ground or treetops nearby (so the drone
        climbs before ridges and tall stands, not into them), but never above
        DRONE_MAX_ALTITUDE (taller mountains are flown around, see world.flight_altitude).
        Eases to each new height over about ALTITUDE_SMOOTHING seconds, and never gets
        closer than MIN_CLEARANCE to the ground or trees below. dt=None jumps straight there.
        """
        drone = self.drone
        pos = self.drone_draw_pos()
        drone.ground = self.terrain.ground_altitude(pos)
        phase = self.canopy_phase
        if phase in ("under", "exiting"):
            # Between the trunks: follow the ground, always above it and below the branches.
            low, high, target = self.terrain.low_flight(pos)
            if dt is None:
                drone.altitude = target
            else:
                drone.altitude += (target - drone.altitude) * (1 - math.exp(-dt / ALTITUDE_SMOOTHING))
            drone.altitude = min(max(drone.altitude, low), high)
            return
        if phase in ("descending", "climbing"):
            # Straight down into, or up out of, a clearing (there are no branches above it).
            low, _, target = self.terrain.low_flight(pos)
            if phase == "climbing":
                target = self.terrain.flight_altitude(pos)
            if dt is None:
                drone.altitude = target
            else:
                gap = target - drone.altitude
                rate = min(VERTICAL_SPEED, 1.5 * abs(gap) + 1.0)     # slows down as it gets there
                drone.altitude += math.copysign(min(abs(gap), rate * dt), gap)
            drone.altitude = max(drone.altitude, low)
            return
        target = self.terrain.flight_altitude(pos)
        if dt is None:
            drone.altitude = target
        else:
            drone.altitude += (target - drone.altitude) * (1 - math.exp(-dt / ALTITUDE_SMOOTHING))
        # Hard floor: clear the highest ground or treetops of both tiles of the step being flown
        # (not a blend of them), and never above the ceiling (blocked tiles are never entered,
        # so the floor is always under it).
        floor = self.altitude_floor()
        drone.altitude = min(max(drone.altitude, floor), max(self.terrain.max_altitude, floor))

    def altitude_floor(self) -> float:
        """
        Lowest the drone may be right now. Above the trees: the highest ground or treetops of both
        tiles of the step being flown plus the clearance. Down at the trees' level: just above the
        ground or brush (it's under the branches, or in a clearing).
        """
        pos = self.drone_draw_pos()
        if self.flying_low:
            return self.terrain.low_flight(pos)[0]
        start, end, _ = self.drone_visual()
        return max(self.terrain.safe_altitude(start, end), self.terrain.obstacle_altitude(pos) + self.terrain.min_clearance)

    def altitude_ceiling(self) -> float:
        """Highest the drone may be right now: under the branches while it flies between the trunks."""
        if self.under_canopy:
            return self.terrain.low_flight(self.drone_draw_pos())[1]
        return max(self.terrain.max_altitude, self.altitude_floor())

    def _turn(self, dt: float):
        """
        Turn the drawn drone (and its view cone) toward where it is about to fly:
        LOOK_AHEAD tiles along its route, so it turns into corners as they come.
        Hovering, it faces the mission's heading, so the drawn cone matches the scan.
        Drawing only: scanning still uses the mission's heading.
        """
        self.drone.angle = ease_angle(self.drone.angle, self._view_target(), dt,
                                      TURN_SMOOTHING, TURN_SPEED)

    def _view_target(self) -> float:
        """Angle the drone should face this frame."""
        route = self.drone.route
        if route is not None and route.next_cell is not None:
            points = [self.drone_draw_pos()] + list(route.path[1:5])
            angle = look_ahead_angle(points, LOOK_AHEAD)
            if angle is not None:
                return angle
        return HEADING_ANGLES[self.mission.heading]

    def _update_route(self, dt: float):
        """Move the drone along its route and react to each cell it enters."""
        route = self.drone.route
        if route is None and self.canopy_phase in ("descending", "climbing"):
            return            # hovering in a clearing while it drops in or climbs out
        if route is None:
            if not self._next_target():
                self.current_target = None
                self._explore()
            return

        for cell in route.update(dt):
            prev = self.drone.pos
            if not self.terrain.safe_step(prev, cell):
                # Hard constraint, checked once more against the real map: never enter an
                # obstacle or clip its corner. The planner and the rover already refuse such steps,
                # so this only fires if the map changed under a step without the grid knowing.
                self.collisions_prevented += 1
                self.drone.route = None
                self.drone.speed = 0.0
                self.think(OBSTACLE, f"Stopped short of {cell}: {self.terrain.blocked_by(cell) or 'it would clip an obstacle'}. "
                                     f"Replanning.")
                self.grid.grid[:] = self.terrain.blocked_mask().astype(int)
                self._force_replan = "an obstacle appeared on the route"
                if self.goal is not None:
                    self.unreachable.add(self.goal.tile) if self.terrain.is_blocked(self.goal.tile) else None
                    self.goal = None
                return
            self.drone.pos = cell
            self.distance_flown += math.sqrt(2) if prev[0] != cell[0] and prev[1] != cell[1] else 1.0
            self.traveled_path.append(cell)
            self._note_terrain(cell)
            self._handle_action(self.mission.on_move(prev, cell))
            self._note_belief(cell)
            if self.drone.route is not route:   # the mission redirected or stopped the drone
                return
            if self._skip_covered_target():     # camera already covered this box tile
                return

        if route.state == SUCCESS:
            self.drone.route = None
            # Braked to a stop, or still at speed for the next leg (exploring).
            self.drone.speed = 0.0 if route.brake_at_goal else route.velocity
            if self._arrived_in_clearing(route):
                return
            self.log(f"Arrived at {route.goal}. Steps: {len(route.history)}  Replans: {route.replans}")
            if self.goal is not None and route.goal == self.goal.tile:
                self.strategy.reached(self.goal)
                self.goal = None
            if self.returning_home and self.drone.pos == self.start:
                self._land_home()
            elif self.look_at is not None:
                self._look_at_mountain()
            elif not self._continue_operator_queue():
                self._handle_action(self.mission.on_arrival(self.drone.pos))
        elif route.state == STUCK:
            self.drone.route = None
            self.drone.speed = 0.0
            self.log(f"Drone got stuck on the way to {route.goal}.")
            if self.goal is not None and route.goal == self.goal.tile:
                self.think(OBSTACLE, f"No safe way to {route.goal} any more: giving up on it and replanning.")
                self.unreachable.add(route.goal)
                self.strategy.reached(self.goal)
                self.goal = None
            if self.returning_home:
                self._fly_to(self.start, stops_there=True)   # keep trying to get home
            else:
                self._handle_action(self._route_failed())

    def drone_visual(self) -> tuple:
        """
        Where to draw the drone this frame, as (from_cell, to_cell, t):
        the drone is drawn t of the way from from_cell to to_cell.
        Scanning still happens only when a cell is entered.
        """
        route = self.drone.route
        if route is None or route.next_cell is None:
            return (self.drone.pos, self.drone.pos, 0.0)
        # The route's speed changes smoothly, so its progress needs no extra easing.
        return (self.drone.pos, route.next_cell, route.step_progress)

    def drone_draw_pos(self) -> tuple:
        """The drone's drawn position in (fractional) tile coordinates."""
        start, end, t = self.drone_visual()
        return lerp_point(start, end, t)

    def status(self) -> tuple:
        text, percent = self.mission.status()
        if self.outcome == OUTCOME_LOW_BATTERY:
            text = "Landed: low battery"
        elif self.outcome == OUTCOME_BATTERY_DEPLETED:
            text = "Battery empty: drone lost"
        elif self.returning_home and self.outcome is None:
            text = "Returning home"   # the battery row shows why (once found, the headline keeps saying so)
        elif self.outcome is None and self.canopy_phase == "descending":
            text = "Dropping below the trees"
        elif self.outcome is None and self.under_canopy:
            text = "Searching under the canopy"
        elif self.outcome is None and self.canopy_phase == "climbing":
            text = "Climbing above the trees"
        speed = 0.0 if self.paused else self.drone.speed
        return (text, f'Position: {self.drone.pos}', f'Map searched: {percent}%',
                f'Speed: {speed:.1f} tiles/s', f'Altitude: {self.drone.altitude:.0f} m',
                f'Battery: {self.battery.percent:.0f}%{self._battery_note()}')

    @property
    def hours_since_seen(self) -> float:
        """Time since the person was last seen: the time entered at setup plus mission time."""
        return self.setup_elapsed_hours + self.elapsed / 3600

    @property
    def elapsed_hours(self) -> float:
        """Mission time so far, in hours (real time: 3600 seconds is one hour)."""
        return self.elapsed / 3600

    @property
    def elapsed_time(self) -> float:
        """Backward-compatible alias for mission elapsed seconds."""
        return self.elapsed

    @elapsed_time.setter
    def elapsed_time(self, seconds: float):
        self.elapsed = seconds

    def person_label(self):
        """What kind of person the mission is searching for, e.g. "Hiker", or None."""
        if self.mission is None:
            return None
        for kind in self.mission.objects.values():
            if is_person(kind):
                return PERSON_LABELS.get(kind, "Person")
        return None

    def _battery_note(self) -> str:
        """What the battery row says after the percentage."""
        if self.outcome == OUTCOME_LOW_BATTERY:
            return " · landed"
        if self.outcome == OUTCOME_BATTERY_DEPLETED:
            return " · empty"
        if self.landed:
            return " · landed"
        if self.returning_home:
            return " · returning home"
        minutes = int(self.battery.seconds_left() // 60)   # round down: never promise more than is left
        if minutes >= 1:
            return f" · {minutes} min remaining"
        return " · under 1 min remaining"

    # --- Internal helpers ---

    def _fly_to(self, tile: tuple, stops_there: bool = False, low: bool = False) -> bool:
        """
        Plan a route to tile and start flying it. Returns False if tile can't be reached.
        stops_there: the drone brakes to a stop at tile (operator destinations, inspections);
        exploration flights keep their speed into the next leg.
        low: fly under the trees (only while already down there: see _fly_toward_goal).
        Down at the trees' level, any other flight first goes to a clearing and climbs out.
        """
        phase = self.canopy_phase
        if phase == "approach":
            self._reset_canopy()                       # a new plan: the dive is off
        elif phase in ("descending", "climbing"):      # hovering in a clearing: climb out, then go
            self._climb_out(then=(tile, stops_there))
            return True
        elif phase in ("under", "exiting") and not low:
            return self._leave_canopy(tile, stops_there)
        low = low and phase in ("under", "exiting")
        grid = self._low_grid() if low else self.grid

        old = self.drone.route
        self.drone.route = None
        self.look_at = None   # a new flight cancels any pending look at a mountain tile
        self._route_grid = grid
        if tile == self.drone.pos:
            if old is not None and old.next_cell is not None and old.step_progress > 0:
                self._turn_back(old, tile)   # partway out of this tile: fly back into it
            return True

        rover = Rover(grid, self.drone.pos, tile,
                      sensor_radius=DRONE_SENSOR_RADIUS, speed=self.speed * (UNDER_CANOPY_SPEED if low else 1.0),
                      diagonal_cost=math.sqrt(2) if EQUAL_SPEED_ALL_DIRECTIONS else 1.0,
                      acceleration=self.acceleration, start_speed=self.drone.speed,
                      brake_at_goal=stops_there)
        if not rover.is_goal_reachable():
            return False

        rover.plan_ahead()   # know the first cell now, so drawing can move toward it
        self._finish_current_step(old, rover, tile)
        self.drone.route = rover
        if not low:
            self._explain_route(rover)
        return True

    # --- Under the canopy ---

    def _low_grid(self) -> Grid:
        """Where the drone can fly low (kept up to date in place, so routes being flown see changes)."""
        key = (self.terrain.version, self.terrain.max_altitude, id(self.terrain.terrain))
        cached = self._low_grid_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        mask = self.terrain.low_blocked_mask().astype(int)
        if cached is not None and cached[1].grid.shape == mask.shape:
            grid = cached[1]
            grid.grid[:] = mask
        else:
            grid = Grid(self.terrain.width, self.terrain.height, obstacle_ratio=0.0)
            grid.grid = mask
        self._low_grid_cache = (key, grid)
        return grid

    def _low_steps(self, start: tuple, limit: int):
        """Breadth-first over the low-flight grid: yields (tile, steps from start), nearest first."""
        grid = self._low_grid()
        if grid.grid[start[1], start[0]]:
            return
        seen = {start}
        frontier = [start]
        for depth in range(limit + 1):
            for tile in frontier:
                yield tile, depth
            nxt = []
            for x, y in frontier:
                for n in grid.get_neighbors(x, y):
                    if n not in seen:
                        seen.add(n)
                        nxt.append(n)
            frontier = nxt
            if not frontier:
                return

    def _above_and_below_pod(self, tile: tuple) -> tuple:
        """(chance one look from above spots a person on tile, chance one look from under the branches does)."""
        x, y = tile
        above = float(self.expected_pod[y, x]) if self.expected_pod is not None else 1.0
        _, clarity = weather_effects(self.weather)
        below = detection_probability(100 * clarity, cover_under_canopy(self.terrain.terrain[y][x]))
        return above, below

    def _worth_going_under(self, tile: tuple) -> bool:
        """
        Is it best to search around tile from below the branches? Yes when tile is in woods tall
        enough to fly under, most of the area around it is too, and the crowns hide the ground so
        well that a look from above rarely spots anyone there, while one from below would.
        (Low flight is slower and sees less far, so open ground is always searched from above.)
        """
        if not self.config.under_canopy or self.expected_pod is None or self.belief is None:
            return False
        t = self.terrain
        if not t.can_fly_under(tile):
            return False
        x0, y0 = tile
        area = [(x, y) for y in range(y0 - 2, y0 + 3) for x in range(x0 - 2, x0 + 3) if t.in_bounds((x, y))]
        woods = [c for c in area if t.can_fly_under(c)]
        if len(woods) < DIVE_MIN_FOREST * len(area):
            return False
        if self.belief.area_mass(woods) < DIVE_MIN_MASS:
            return False             # not enough at stake to pay for the slow trip in and out
        above = sum(self._above_and_below_pod(c)[0] for c in woods) / len(woods)
        below = sum(self._above_and_below_pod(c)[1] for c in woods) / len(woods)
        return above < DIVE_MAX_POD and below >= DIVE_GAIN * above

    def _dive_entry_for(self, tile: tuple):
        """The clearing to drop in through to reach tile under the trees (None if there's none near)."""
        reachable = self.reachable_tiles()
        best = None
        for clearing, depth in self._low_steps(tile, DIVE_MAX_ENTRY):
            if not self.terrain.is_clearing(clearing) or clearing not in reachable:
                continue
            score = octile(self.drone.pos, clearing) + 2 * depth
            if best is None or score < best[0]:
                best = (score, clearing)
        return best[1] if best else None

    def _fly_toward_goal(self, goal) -> bool:
        """
        Fly to a strategy goal the best way: above the trees as usual, or under them where the
        crowns hide the ground (dropping in through a clearing near it; staying low if already
        down there and the goal is close). Returns False if it can't be reached.
        """
        tile = goal.tile
        phase = self.canopy_phase
        worth = self._worth_going_under(tile) and not self.returning_home
        if phase in ("under", "exiting"):
            if worth:
                steps = next((d for t, d in self._low_steps(self.drone.pos, STAY_LOW_RANGE) if t == tile), None)
                if steps is not None:
                    self.canopy_phase = "under"
                    self._after_climb = None
                    return self._fly_to(tile, low=True)
            return self._fly_to(tile)                  # climbs out through a clearing first
        if phase in (None, "approach") and worth and self.battery.percent >= DIVE_MIN_BATTERY:
            entry = self._dive_entry_for(tile)
            if entry is not None:
                ok = entry == self.drone.pos or self._fly_to(entry, stops_there=True)
                if ok:
                    self._dive_entry, self._dive_goal = entry, tile
                    above, below = self._above_and_below_pod(tile)
                    name = terrain_name(self.terrain.terrain[tile[1]][tile[0]]).lower()
                    height = self.terrain.vegetation_height(*tile)
                    self.think(PLAN, f"{tile} is under {name} {height:.0f} m tall: from above one look only "
                                     f"spots someone there {above:.0%} of the time, from below the branches "
                                     f"{below:.0%}. Going in under the canopy through the clearing at {entry}.",
                               key="dive", cooldown=20)
                    if entry == self.drone.pos:
                        self._start_descent()
                    else:
                        self.canopy_phase = "approach"
                    return True
        return self._fly_to(tile)

    def _start_descent(self):
        self.canopy_phase = "descending"
        self.drone.route = None
        self.drone.speed = 0.0
        self.dives += 1
        _, _, low = self.terrain.low_flight(self.drone.pos)
        self.think(OBSTACLE, f"Dropping into the clearing at {self.drone.pos} to {low - self.drone.ground:.0f} m "
                             f"above the ground, below the lowest branches.")

    def _climb_out(self, then=None):
        """Hover in this clearing and climb back above the trees; then fly then=(tile, stops_there)."""
        if self.canopy_phase != "climbing":
            self.think(OBSTACLE, f"Climbing out of the clearing at {self.drone.pos} back above the trees.")
        self.canopy_phase = "climbing"
        self.drone.route = None
        self.drone.speed = 0.0
        self._after_climb = then
        self.drone.hold = then is not None

    def _leave_canopy(self, tile: tuple, stops_there: bool) -> bool:
        """Under the trees and asked to fly somewhere else: go to a clearing (toward tile), climb out, then go."""
        route = self.drone.route
        if self.terrain.is_clearing(self.drone.pos) and (route is None or route.step_progress <= 0.05):
            self._climb_out(then=(tile, stops_there))
            return True
        if self.canopy_phase == "exiting" and self.drone.route is not None:
            self._after_climb = (tile, stops_there)    # already on the way out: go there after
            return True
        best = None
        for clearing, depth in self._low_steps(self.drone.pos, EXIT_SEARCH):
            if not self.terrain.is_clearing(clearing):
                continue
            score = 2 * depth + octile(clearing, tile)
            if best is None or score < best[0]:
                best = (score, clearing)
        if best is None:                               # no clearing in reach: stay low all the way
            return self._fly_to(tile, stops_there, low=True)
        exit_tile = best[1]
        if not self._fly_to(exit_tile, stops_there=True, low=True):
            return False
        self.canopy_phase = "exiting"
        self._exit_tile = exit_tile
        self._after_climb = (tile, stops_there)
        self.think(PLAN, f"Heading for the clearing at {exit_tile} to climb out from under the trees, "
                         f"then on to {tile}.", key="exit", cooldown=10)
        return True

    def _arrived_in_clearing(self, route) -> bool:
        """A route ended: if it was to a clearing to drop into or climb out of, start that. True if so."""
        if self.canopy_phase == "approach" and route.goal == self._dive_entry:
            self._start_descent()
            return True
        if self.canopy_phase == "exiting" and route.goal == self._exit_tile:
            self._climb_out(then=self._after_climb)
            return True
        return False

    def _update_canopy(self, dt: float):
        """Finish dropping in (then fly low to the goal) or climbing out (then make the waiting flight)."""
        phase = self.canopy_phase
        if self.under_canopy and dt:
            self.time_under_canopy += dt
        if phase == "descending":
            _, _, low = self.terrain.low_flight(self.drone.pos)
            if self.drone.altitude <= low + 0.3:
                self.canopy_phase = "under"
                self.mission.under_canopy = True
                goal = self._dive_goal
                speed = self.speed * UNDER_CANOPY_SPEED
                self.think(PLAN, f"Under the canopy: flying between the trunks at {speed:.1f} tiles/s. The camera "
                                 f"sees the forest floor now, but only {3} tiles ahead.", key="under", cooldown=20)
                if goal is None or self.outcome is not None or not self._fly_to(goal, low=True):
                    self._climb_out()
        elif phase == "climbing":
            if self.drone.altitude >= self.terrain.flight_altitude(self.drone.pos) - 0.5:
                then = self._after_climb
                self._reset_canopy()
                self.mission.under_canopy = False
                if then is not None and (self.outcome is None or self.returning_home):
                    tile, stops = then
                    if not self._fly_to(tile, stops):
                        self.goal = None

    def _explain_route(self, rover):
        """If the planned route bends around obstacles, say what it's avoiding (the dialogue)."""
        path = rover.path or []
        if len(path) < 3:
            return
        length = sum(math.sqrt(2) if a[0] != b[0] and a[1] != b[1] else 1.0 for a, b in zip(path, path[1:]))
        straight = octile(path[0], path[-1])
        if length < DETOUR_RATIO * straight or length - straight < 3:
            return
        (x0, y0), (x1, y1) = path[0], path[-1]
        steps = int(max(abs(x1 - x0), abs(y1 - y0)))
        for i in range(1, steps):
            t = (round(x0 + (x1 - x0) * i / steps), round(y0 + (y1 - y0) * i / steps))
            if self.terrain.is_blocked(t):
                self.think(OBSTACLE, f"Detouring around {self.terrain.blocked_by(t)} at {t} "
                                     f"(ceiling {self.terrain.max_altitude:.0f} m): the route to {path[-1]} is "
                                     f"{length - straight:.0f} tiles longer than flying straight.",
                           key="detour", cooldown=8)
                return

    def _note_terrain(self, cell: tuple):
        """Entered cell: if it's under tall trees, say the drone climbed to clear them."""
        h = self.terrain.vegetation_height(*cell)
        if h >= TALL_VEGETATION and not self.flying_low:
            name = terrain_name(self.terrain.terrain[cell[1]][cell[0]]).lower()
            self.think(OBSTACLE, f"Climbing to about {self.terrain.flight_altitude(cell):.0f} m to clear "
                                 f"{name} {h:.0f} m tall at {cell} (keeping {self.terrain.min_clearance:.0f} m above the canopy).",
                       key="climb", cooldown=30)

    def _note_belief(self, cell: tuple):
        """After a look: mention what it did to the belief, now and then (not every step)."""
        m = self.mission
        if m is None or self.belief is None or m.found is not None:
            return
        if m.last_cleared >= 0.01:
            self.think(BELIEF, f"Saw nobody around {cell}: that cleared {m.last_cleared:.1%} of the probability; "
                               f"{self.belief.probability_of_success:.0%} chance the search so far would have found them.",
                       key="cleared", cooldown=12)
        if self.under_canopy:
            return
        canopy = [(t, pod) for t, pod in m.last_pods.items()
                  if self.terrain.vegetation_height(*t) >= TALL_VEGETATION and 0 < pod < 0.5
                  and m.last_pods and self.belief.at(t) > 0]
        if canopy:
            tile, pod = max(canopy, key=lambda tp: self.belief.at(tp[0]))
            name = terrain_name(self.terrain.terrain[tile[1]][tile[0]])
            share = f"{pod:.0%}" if pod >= 0.01 else "under 1%"
            self.think(BELIEF, f"{name} at {tile}: the canopy hides the ground, so one look only rules out "
                               f"{share} there. It stays on the list for another pass.", key="canopy", cooldown=40)

    def _turn_back(self, old, tile):
        """
        The new destination is the tile the drone is partway out of. Turn around on
        the spot and fly back into it, from where it is drawn now (no snap back).
        """
        step_to, cost, done = old.next_cell, old._step_cost(), old._step_timer
        self.drone.pos = step_to          # fly the step in reverse: from step_to back to tile
        rover = Rover(self._route_grid or self.grid, step_to, tile,
                      sensor_radius=DRONE_SENSOR_RADIUS, speed=old.speed,
                      diagonal_cost=math.sqrt(2) if EQUAL_SPEED_ALL_DIRECTIONS else 1.0,
                      acceleration=self.acceleration, start_speed=0.0, brake_at_goal=True)
        rover.plan_ahead()
        rover._step_timer = max(0.0, cost - done)
        self.drone.route = rover

    def _finish_current_step(self, old, rover, tile):
        """
        A new route was planned while the drone was partway into a step. Keep that
        step (and how far along it the drone is) instead of starting again from the
        cell it is leaving: otherwise every replan snaps the drone back, and clicking
        quickly keeps it stuck in place. If the new route goes another way, the drone
        finishes the step first, then turns.
        """
        if old is None or old.next_cell is None or old.step_progress <= 0 or not rover.path:
            return
        step_to = old.next_cell
        if len(rover.path) < 2 or rover.path[1] != step_to:
            onward, _ = astar(self._route_grid or self.grid, step_to, tile)
            if onward is None:
                return
            rover.path = [self.drone.pos] + onward
            rover.current_target = tile
        rover._step_timer = old._step_timer

    def _explore(self):
        """Idle drone: pick the next place to search (the strategy decides) and fly there."""
        m = self.mission
        if (m.found is not None or self.coverage_done or self.returning_home
                or m.operator_target is not None or m.current_poi is not None):
            return
        if self.belief is not None:
            self._go_to_next_goal()
            return
        self._explore_nearest()

    def _affordable(self, tile: tuple) -> bool:
        """True if the battery can take the drone to tile and then home, with the usual margin."""
        home = self.home_routes.get(tile)
        if home is None:
            return False
        trip = flight_cost(octile(self.drone.pos, tile) + home[0], self.speed) + CLIMB_DRAIN * home[1]
        return self.battery.charge > trip * RETURN_MARGIN + RETURN_RESERVE * self.battery.capacity

    def _go_to_next_goal(self, reason: str = None) -> bool:
        """
        Ask the strategy for the best goals and fly to the first one that can be reached and
        afforded. reason: why this is a replan (None for an ordinary next leg).
        """
        old = self.goal
        goals = self.strategy.candidates(self)
        if not goals:
            self.goal = None
            if not self.coverage_done:
                self.coverage_done = True
                self.log("Search area fully covered.")
                self.think(PLAN, "Every tile the drone can reach has been searched thoroughly (or excluded): "
                                 "search area covered. Hovering until told otherwise.")
            return False
        too_far = 0
        for goal in goals:
            if not self._affordable(goal.tile):
                too_far += 1
                continue
            if self._fly_toward_goal(goal):
                self.goal = goal
                self._goal_unsearched = self._unsearched_share(goal.tile)
                changed = old is None or old.tile != goal.tile
                if reason and changed:
                    self.replans += 1
                    self.replan_reasons[reason] += 1
                    self.think(REPLAN, f"Replanning because {reason}. New goal {goal.tile}: {goal.reason}.")
                elif changed:
                    far = old is None or octile(old.tile, goal.tile) > 6
                    self.think(PLAN, f"Heading to {goal.tile}: {goal.reason}.",
                               key="heading", cooldown=0 if far else 15)
                self.log(f"Exploring toward {goal.tile}")
                return True
            self.unreachable.add(goal.tile)   # don't try it again, but don't count it as searched
            self.strategy.reached(goal)
        if too_far == len(goals):
            self.think(BATTERY, f"Battery at {self.battery.percent:.0f}%: none of the remaining likely areas can "
                                f"be reached and still get home, so heading home now.")
            self._return_home()
        return False

    def _unsearched_share(self, tile: tuple, radius: int = 1) -> float:
        """
        How much of the belief around tile is still unsearched (0-1): what the camera hasn't
        ruled out there, relative to before anything was searched. Unlike the tile's share of the
        whole map, operator changes elsewhere don't move it.
        """
        b = self.belief
        x, y = tile
        ys = slice(max(0, y - radius), y + radius + 1)
        xs = slice(max(0, x - radius), x + radius + 1)
        open_ = ~b.excluded[ys, xs]
        before = float((b.prior[ys, xs] * b.weight[ys, xs] * open_).sum())
        if before <= 0:
            return 0.0
        return float((b.prior[ys, xs] * b.weight[ys, xs] * b.miss[ys, xs] * open_).sum()) / before

    def _check_replan(self, now: bool = False):
        """
        Is the current plan out of date? Checked every REPLAN_INTERVAL mission seconds (and at
        once after operator input). Triggers:
          - forced: new obstacles (ceiling change), the strategy changed, the goal was excluded
          - the goal became unreachable, or the battery can no longer afford it (and home)
          - the goal's area was already covered on the way (its probability fell below STALE_GOAL)
          - a much likelier area appeared, from observations or operator input (BETTER_GOAL,
            OPERATOR_BETTER), for strategies that go where the probability is
        Only while exploring on its own: operator orders and close looks at something run first.
        """
        if not now and self.elapsed < self._next_replan_check:
            return
        self._next_replan_check = self.elapsed + REPLAN_INTERVAL
        m = self.mission
        if m is None or self.belief is None or self.outcome is not None or self.returning_home:
            return
        operator, self._operator_changed = self._operator_changed, False
        forced, self._force_replan = self._force_replan, None
        if m.operator_target is not None or m.current_poi is not None or self.targets:
            if operator or forced:
                self._force_replan = forced
                self._operator_changed = operator
            return
        if (forced or operator) and self.coverage_done:
            self.coverage_done = False
            self.unreachable = set()
        goal = self.goal
        if goal is None or self.drone.route is None:
            if forced:
                self.unreachable = set()
            return            # the next leg will be chosen with the new map anyway
        reason = forced
        if reason is None:
            gx, gy = goal.tile
            if self.terrain.is_blocked(goal.tile) or self.belief.excluded[gy, gx]:
                reason = f"{goal.tile} can no longer be searched"
            elif not self._affordable(goal.tile):
                reason = f"the battery ({self.battery.percent:.0f}%) can no longer afford {goal.tile} and the trip home"
        if reason is None:
            unsearched = self._unsearched_share(goal.tile)
            at_start = getattr(self, "_goal_unsearched", 1.0) or 0.0
            near = octile(self.drone.pos, goal.tile) <= NEAR_GOAL
            if at_start > 0 and unsearched < STALE_GOAL * at_start and not near:
                reason = (f"the area around {goal.tile} was already covered on the way there "
                          f"({unsearched:.0%} of it still unsearched, was {at_start:.0%})")
            elif self.strategy.opportunistic:
                best = self.strategy.candidates(self, limit=1)
                current = self.strategy.score(self, goal.tile)
                ratio = OPERATOR_BETTER if operator else BETTER_GOAL
                if (best and best[0].tile != goal.tile and best[0].score > current * ratio
                        and octile(best[0].tile, goal.tile) > 2):
                    if operator:
                        reason = f"the operator's change made {best[0].tile} the better place to search"
                    else:
                        reason = (f"what it has seen made {best[0].tile} {best[0].score / max(current, 1e-12):.1f}x "
                                  f"more worth searching than {goal.tile}")
        if reason is None:
            if operator:
                self.think(PLAN, f"Operator change noted: {goal.tile} is still the best place to search next.",
                           key="still-best", cooldown=5)
            return
        if "covered on the way" in reason or "can no longer" in reason:
            self.strategy.reached(goal)
            if "can no longer" in reason:
                self.unreachable.add(goal.tile)
        self.goal = None
        if not self._go_to_next_goal(reason) and self.goal is None and not self.returning_home:
            self.drone.route = None

    def _explore_nearest(self):
        """Exploring without a probability map: fly to the nearest tile not seen yet."""
        m = self.mission

        # Try a few candidates per frame; the rest get their turn next frame.
        candidates = [t for t in m.search_candidates(self.drone.pos) if t not in self.unreachable]
        for tile in candidates[:10]:
            if self.terrain.is_blocked(tile):
                pass   # a peak or anything above the ceiling: no-fly zone, nothing to search there
            elif self._fly_to(tile):
                self.log(f"Exploring toward {tile}")
                return
            self.unreachable.add(tile)   # don't try it again, but don't count it as searched

        if len(candidates) <= 10:
            self.coverage_done = True
            self.log("Search area fully covered.")

    def _look_at_mountain(self):
        """Arrived beside a mountain tile: turn to face it and scan."""
        tile, self.look_at = self.look_at, None
        self.mission.heading = heading_toward(self.drone.pos, tile)
        self.mission.last_step = None
        self._handle_action(self.mission.look(self.drone.pos))
        if tile not in self.mission.searched:   # still hidden (e.g. behind another mountain): skip it
            self.unreachable.add(tile)

    def _route_failed(self):
        if self.current_target in self.area_tiles and self.mission.operator_target == self.current_target:
            self.mission.operator_target = None   # skip this box tile and keep searching the box
            self._next_target()
            return None
        if self.mission.operator_target is not None:
            return self.mission.operator_failed()
        return self.mission.poi_unreachable()

    def _handle_action(self, action):
        """Carry out what the mission decided."""
        while action is not None:
            kind = action[0]

            if kind == "found":
                self.drone.route = None
                self.drone.speed = 0.0
                self.goal = None
                self.clear_targets()   # stop the search; queued targets are no longer needed
                if self.outcome is None:
                    self.found_time = round(self.elapsed, 2)
                    self.think(FOUND, f"Person identified at {action[1]} after {self.elapsed:.0f} s. "
                                      f"Notifying the operator.")
                    self.outcome = OUTCOME_FOUND
                    self._capture_mission_summary()
                self.returning_home = False
                self.log(f"PERSON FOUND ({self.mission.objects.get(action[1])}) at {action[1]}")
                return

            if kind == "investigate":
                poi = action[1]
                self.log(f"Investigating {poi}")
                self.think(FOUND, f"Something I can't make out at {poi}: flying closer for a look.",
                           key=f"poi{poi}", cooldown=60)
                lookout = self._lookout_for(poi)
                self.mission.inspect_from = lookout
                if lookout is None or not self._fly_to(lookout, stops_there=True):
                    action = self.mission.poi_unreachable()
                    continue
                if not self.drone.moving:   # already on the POI
                    action = self.mission.on_arrival(self.drone.pos)
                    continue
                return

            if kind == "cleared":
                self.log(f"{action[1]} checked: {action[2]}")
                what = (action[2] or "nothing").lower()
                self.think(FOUND, f"{action[1]} was {'a ' + what if action[2] else 'nothing'}, not the person. "
                                  f"Back to the search.")
                action = self.mission.start_next()
                if action is None:
                    self.drone.route = None
                continue

            return

    def reset_drone_pos(self):
        """Put the drone back on its start tile, drop operator targets, and resume the search."""
        if (self.mission is None or self.mission_summary is not None
                or self.outcome in BATTERY_OUTCOMES or self.landed):
            return
        self.drone.pos = self.start
        self.drone.route = None
        self.drone.speed = 0.0
        self._reset_canopy()
        self._update_altitude(None)
        if self.returning_home:   # already heading home: this just gets it there
            self._land_home()
            return
        self.clear_targets()
        self.mission.interrupt()
        self._handle_action(self.mission.look(self.drone.pos))

    # --- Experiments ---

    def metrics(self) -> dict:
        """Key numbers for comparing missions (dashboard and experiment table)."""
        m = self.mission
        if m is None:
            state = "setup"
        elif self.outcome is not None:
            state = self.outcome
        elif self.elapsed == 0:
            state = "ready"
        else:
            state = "running"
        return {
            "state": state,
            "found": self.outcome == OUTCOME_FOUND,
            "time_to_find": self.found_time,
            "elapsed": self.elapsed,
            "area_covered": round(m.percent_searched, 1) if m else 0.0,
            "battery_used": round(100.0 - self.battery.percent, 1),
            "replans": self.replans,
            "probability_cleared": round(float(100 * self.belief.probability_of_success), 1) if self.belief else 0.0,
            "distance_flown": round(self.distance_flown, 1),
            "operator_actions": self.operator_actions,
            "collisions_prevented": self.collisions_prevented,
            "dives": self.dives,
            "time_under_canopy": round(self.time_under_canopy, 1),
        }

    @classmethod
    def from_scenario(cls, scenario: Scenario, config: SimConfig = None, log=None, terrain: TerrainMap = None,
                      start_mission: bool = True) -> "Simulation":
        """
        A simulation of a scenario: same seed, same map and, once the scenario has its objects,
        the person exactly where they were. terrain: an existing map to copy instead of making
        it again from the seed (the copy is this simulation's own).
        """
        sim = cls(scenario.width, scenario.height, seed=scenario.seed, landscape=dict(scenario.landscape),
                  config=config, terrain=terrain, log=log or (lambda *_: None))
        sim.weather = scenario.weather
        sim.person_type = scenario.person_type
        sim.setup_person_type = scenario.person_type
        sim.setup_elapsed_hours = scenario.elapsed_hours
        sim.elapsed_minutes = round(scenario.elapsed_hours * 60)
        if start_mission and scenario.lkp is not None:
            sim.post_lkp_setup(tuple(scenario.lkp), person_type=scenario.person_type,
                               elapsed_hours=scenario.elapsed_hours,
                               objects=dict(scenario.objects) if scenario.objects else None)
        return sim

    def run_headless(self, max_seconds: float = 3600.0, dt: float = 0.1, budget: float = None) -> bool:
        """
        Fly the mission without drawing: dt-second steps until it ends or max_seconds of mission
        time pass. budget: optional wall-clock seconds to spend before returning (call again
        to carry on). Returns True once the mission is over (or out of time).
        """
        stop = time.perf_counter() + budget if budget is not None else None
        while self.mission is not None and self.mission_summary is None and not self.landed:
            if self.outcome in BATTERY_OUTCOMES or self.elapsed >= max_seconds:
                break
            if self.outcome == OUTCOME_FOUND:
                break
            self.update(dt)
            if stop is not None and time.perf_counter() > stop:
                return False
        return True
