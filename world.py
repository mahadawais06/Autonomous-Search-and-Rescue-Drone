"""
Terrain map for the search area. No pygame here, so it can be tested headless.

Terrain codes come from target_identifier (EMPTY, TREE, MOUNTAIN, ...).
The map is stored as rows, indexed terrain[y][x], so it can be passed
straight to Mission and the target identification functions.
"""

import copy
import heapq
import random
import math
from collections import deque

import numpy as np

import config
import terrain_gen
from grid import Grid, DIRECTIONS
from target_identifier import (EMPTY, TREE, MOUNTAIN, BLOCKING_TILES, WATER, SAND, MOUNTAIN_TOP,
                               FIELD, TRAIL, BRUSH, CONIFER, VEGETATION, VEGETATION_TILES, FOREST_TILES,
                               terrain_name)

# Relative odds of each terrain type when generating a random map.
TERRAIN_WEIGHTS = {EMPTY: 2, TREE: 1}
ELEVATION_RANGE = (config.MIN_ELEVATION, config.MAX_ELEVATION)   # tile height offset, in pixels
TREE_HEIGHT = config.TREE_HEIGHT   # (shortest, tallest) trees, in metres
CONTOUR_ELEVATIONS = {0, 20, 40, 60}
MIN_START_AREA_SHARE = 0.25   # drone start must reach at least this share of open tiles
# Elevation bands, as a share of the elevation range (0 = lowest, 1 = highest).
WATER_LEVEL = 0.2
SAND_LEVEL = 0.25
MOUNTAIN_LEVEL = 0.7
PEAK_LEVEL = 0.95
LOWLAND_MOISTURE = 0.4        # share of moisture that comes from being low ground (water collects there)
# Natural terrain bands, in metres above lake level. Ground too high for the drone to clear
# (config.DRONE_MAX_ALTITUDE) is a peak it has to fly around.
TREE_LINE = 230               # no forest above this
ROCK_LINE = 250               # bare rock above this (the drone can still fly over it)
# Land cover chosen on the setup screen: roughly this share of open ground is forest.
LAND_COVER = {"FOREST": 0.55, "MIXED": 0.34, "PLAINS": 0.12}
# Vegetation: conifers take over from leafy (deciduous) trees on higher and drier ground, and
# brush grows along forest edges and in the subalpine band below the bare rock.
CONIFER_LINE = 110            # metres: forest above this is mostly conifers
CONIFER_DRYNESS = 0.42        # forest drier than this (moisture 0-1) is conifers at any height
BRUSH_EDGE_SHARE = 0.55       # roughly this share of open grass next to a forest is brush
SUBALPINE_BRUSH = 40          # metres below the tree line where scrub starts on open ground


class TerrainMap:
    def __init__(self, width: int, height: int, seed=None, cover: str = "MIXED",
                 fields: bool = True, trails: bool = True):
        """
        cover: "FOREST" (mostly forest), "MIXED", or "PLAINS" (wide open grassland).
        fields, trails: False leaves out mud fields or hiking trails (natural terrain only).
        Every new map made by randomize() keeps these choices.
        """
        self.width = width
        self.height = height
        self.cover = cover if cover in LAND_COVER else "MIXED"
        self.fields = fields
        self.trails_on = trails
        self.rng = random.Random(seed)
        self.terrain = []     # terrain[y][x] -> terrain code
        self.elevation = []   # elevation[y][x] -> height offset used when drawing
        self.contours = []    # contours[y][x] -> True if a contour line crosses the tile
        self.moisture = []    # moisture[y][x] -> 0 (dry) to 1 (wet), only changes how the map looks
        self.tree_height = [] # tree_height[y][x] -> metres the trees stand above the ground (0: none)
        self.trails = []      # hiking trails, each a list of (x, y) tiles (only changes how they look)
        self.version = 0      # goes up whenever the terrain changes, so drawings know to redo it
        self._clearance = None        # (cache key, heights): see clearance_altitude
        # Flight limits of the drone flying over this map (set per simulation, see
        # Simulation.set_max_altitude): a tile is an obstacle when the ground plus whatever grows
        # on it, plus the safety clearance, is higher than the drone may fly.
        self.max_altitude = config.DRONE_MAX_ALTITUDE
        self.min_clearance = config.MIN_CLEARANCE
        self.cruise_height = config.CRUISE_HEIGHT
        self.randomize()

    def copy(self) -> "TerrainMap":
        """An independent copy (same map, nothing shared), e.g. for a cloned simulation."""
        return copy.deepcopy(self)

        

    def generate_elevation(self):
        elevation = [[0.0 for _ in range(self.width)]
                    for _ in range(self.height)]
        
        num_hills = max(2, (self.width * self.height) // 50)

        for _ in range(num_hills):
            cx = self.rng.uniform(0, self.width)
            cy = self.rng.uniform(0, self.height)

            
            height = self.rng.uniform(-12, 15)
            radius = self.rng.uniform(2, 5)

            for y in range(self.height):
                for x in range(self.width):
                    distance_sq = (x - cx) ** 2 + (y - cy) ** 2

                    contribution = height * math.exp(
                        -distance_sq / (2 * radius ** 2)
                    )

                    elevation[y][x] += round(contribution,4)
        # print(elevation)
        # Add small-scale variation
        # for y in range(self.height):
        #     for x in range(self.width):
        #         elevation[y][x] += self.rng.uniform(-2, 2)

        # Normalize to desired elevation range
        min_elev = min(map(min, elevation))
        max_elev = max(map(max, elevation))
        if max_elev == min_elev:   # flat map (e.g. a single tile): avoid dividing by zero
            max_elev = min_elev + 1

        for y in range(self.height):
            for x in range(self.width):
                normalized = (elevation[y][x] - min_elev) / (
                    max_elev - min_elev
                )

                elevation[y][x] = round(
                    ELEVATION_RANGE[0] +
                    normalized * (ELEVATION_RANGE[1] - ELEVATION_RANGE[0])
                )

        return elevation

    def randomize(self):
        """Fill the map with random terrain and mark contour lines."""
        if config.NATURAL_TERRAIN:
            self._natural_terrain()
        else:
            self._random_hills()
        # Contour lines are a separate layer, so they never change the terrain.
        self.contours = [[any(abs(self.elevation[y][x] - level) < 2
                              for level in CONTOUR_ELEVATIONS)
                          for x in range(self.width)]
                         for y in range(self.height)]
        self.texture_seed = self.rng.randrange(2**32)   # same map, same look, even if redrawn
        self.version += 1

    def _natural_terrain(self):
        """Mountain ranges, valleys, rivers, lakes, fields and hiking trails (see terrain_gen)."""
        low, high = ELEVATION_RANGE
        land = terrain_gen.generate(self.width, self.height, self.rng.randrange(2**32), WATER_LEVEL,
                                    trail_limit=self._height_at(ROCK_LINE),
                                    forest_share=LAND_COVER[self.cover],
                                    fields=self.fields, trails=self.trails_on)
        height = land["height"]
        self.elevation = np.rint(low + height * (high - low)).astype(int).tolist()
        metres = np.array([[self._tile_metres(x, y) for x in range(self.width)]
                           for y in range(self.height)])
        lake, river = land["lake"], land["river"]
        # Beaches: low ground right next to a lake.
        near_lake = np.zeros_like(lake)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near_lake |= np.roll(np.roll(lake, dy, axis=0), dx, axis=1)
        forest = land["forest"] & (metres <= TREE_LINE)
        moisture = land["moisture"]
        vrng = np.random.default_rng(self.rng.randrange(2**32))
        patchy = self._patch_noise(vrng, height.shape, 4.0)      # -1..1, a few tiles across
        conifer = forest & ((metres >= CONIFER_LINE + 25 * patchy)
                            | (moisture + 0.15 * patchy < CONIFER_DRYNESS))
        codes = np.full(height.shape, EMPTY)
        codes[forest] = TREE
        codes[conifer] = CONIFER
        codes[land["field"]] = FIELD
        codes[near_lake & (height < SAND_LEVEL) & ~lake] = SAND
        padded_forest = np.pad(forest, 1)
        by_forest = sum(padded_forest[1 + dy:1 + dy + self.height, 1 + dx:1 + dx + self.width]
                        for dy in (-1, 0, 1) for dx in (-1, 0, 1)) > 0
        scrub = (by_forest & (patchy > 1 - 2 * BRUSH_EDGE_SHARE)) | (
            (metres > TREE_LINE - SUBALPINE_BRUSH) & (metres <= ROCK_LINE) & (patchy > -0.3))
        codes[(codes == EMPTY) & scrub & ~lake & ~land["river"]] = BRUSH
        codes[land["trail"]] = TRAIL
        rock = metres > ROCK_LINE
        padded = np.pad(rock, 1)
        rock_around = sum(padded[1 + dy:1 + dy + self.height, 1 + dx:1 + dx + self.width]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - rock
        codes[rock & (rock_around >= 2)] = MOUNTAIN            # a lone knoll stays grassy
        codes[metres + config.MIN_CLEARANCE > config.DRONE_MAX_ALTITUDE] = MOUNTAIN_TOP
        codes[lake | river] = WATER
        self.terrain = codes.tolist()
        self.moisture = land["moisture"].tolist()
        # Each kind of vegetation gets a height inside its own range (VEGETATION); trees thin
        # out and shrink toward the tree line.
        shrink = np.clip(1 - metres / TREE_LINE, 0.3, 1)
        heights = np.zeros(height.shape)
        for code in VEGETATION_TILES:
            low_h, high_h = VEGETATION[code]["height"]
            if code == BRUSH:
                share = (patchy + 1) / 2
            else:
                share = land["stature"] * shrink
            heights = np.where(codes == code, low_h + np.clip(share, 0, 1) * (high_h - low_h), heights)
        self.tree_height = np.rint(heights).astype(int).tolist()
        self.trails = [path for path in land["trails"]]

    @staticmethod
    def _patch_noise(rng, shape: tuple, cell: float) -> np.ndarray:
        """Smooth random patches in [-1, 1], about cell tiles across."""
        rows, cols = shape
        coarse = rng.uniform(-1, 1, (int(rows / cell) + 2, int(cols / cell) + 2))
        ys = np.arange(rows) / cell
        xs = np.arange(cols) / cell
        y0, x0 = ys.astype(int), xs.astype(int)
        fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        a = coarse[y0][:, x0]
        b = coarse[y0][:, x0 + 1]
        c = coarse[y0 + 1][:, x0]
        d = coarse[y0 + 1][:, x0 + 1]
        out = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
        spread = np.abs(out).max() or 1.0
        return out / spread

    def _height_at(self, metres: float) -> float:
        """Ground height (0-1 share of the elevation range) that is this many metres above lake level."""
        low, high = ELEVATION_RANGE
        return WATER_LEVEL + metres / (config.METRES_PER_ELEVATION * (high - low))

    def _random_hills(self):
        """The original generator: random round hills and dips, random trees."""
        codes = list(TERRAIN_WEIGHTS)
        weights = list(TERRAIN_WEIGHTS.values())
        self.elevation = self.generate_elevation()
        self.terrain = [self.rng.choices(codes, weights, k=self.width)
                        for _ in range(self.height)]
        T_RANGE = ELEVATION_RANGE[1]-ELEVATION_RANGE[0]
        T_MIN = ELEVATION_RANGE[0]
        for i in range(self.height):
            for j in range(self.width):
                if self.elevation[i][j] <= T_RANGE * WATER_LEVEL + T_MIN:
                    self.terrain[i][j] = WATER
                elif self.elevation[i][j] <= T_RANGE * SAND_LEVEL + T_MIN:
                    self.terrain[i][j] = SAND
                elif self.elevation[i][j] >= T_RANGE * PEAK_LEVEL + T_MIN:
                    self.terrain[i][j] = MOUNTAIN_TOP
                elif self.elevation[i][j] >= T_RANGE * MOUNTAIN_LEVEL + T_MIN:
                    self.terrain[i][j] = MOUNTAIN
        self.moisture = self.generate_moisture()
        self.tree_height = [[self.rng.randint(*TREE_HEIGHT) if code == TREE else 0 for code in row]
                            for row in self.terrain]
        self.trails = []

    def generate_moisture(self):
        """
        Smooth 0-1 wetness for each tile: random wet and dry patches, plus
        low ground being wetter. Made after the terrain so it never changes it.
        """
        patches = [[0.0] * self.width for _ in range(self.height)]
        for _ in range(max(2, (self.width * self.height) // 80)):
            cx = self.rng.uniform(0, self.width)
            cy = self.rng.uniform(0, self.height)
            strength = self.rng.uniform(-1, 1)
            radius = self.rng.uniform(3, 8)
            for y in range(self.height):
                for x in range(self.width):
                    distance_sq = (x - cx) ** 2 + (y - cy) ** 2
                    patches[y][x] += strength * math.exp(-distance_sq / (2 * radius ** 2))

        low = min(map(min, patches))
        spread = (max(map(max, patches)) - low) or 1.0
        e_low, e_high = ELEVATION_RANGE
        return [[(1 - LOWLAND_MOISTURE) * (patches[y][x] - low) / spread
                 + LOWLAND_MOISTURE * (e_high - self.elevation[y][x]) / (e_high - e_low)
                 for x in range(self.width)]
                for y in range(self.height)]


    def _tile_metres(self, x: int, y: int) -> float:
        """Height of tile (x, y) in metres above lake level (lakes are 0)."""
        lake_level = ELEVATION_RANGE[0] + WATER_LEVEL * (ELEVATION_RANGE[1] - ELEVATION_RANGE[0])
        return max(0.0, (self.elevation[y][x] - lake_level) * config.METRES_PER_ELEVATION)

    def _blend(self, height_of, pos: tuple) -> float:
        """height_of(x, y) at pos, which may be between tiles: the four nearest tiles are blended."""
        x = min(max(pos[0], 0.0), self.width - 1.0)
        y = min(max(pos[1], 0.0), self.height - 1.0)
        x0, y0 = int(x), int(y)
        x1, y1 = min(x0 + 1, self.width - 1), min(y0 + 1, self.height - 1)
        fx, fy = x - x0, y - y0
        top = height_of(x0, y0) * (1 - fx) + height_of(x1, y0) * fx
        bottom = height_of(x0, y1) * (1 - fx) + height_of(x1, y1) * fx
        return top * (1 - fy) + bottom * fy

    def _obstacle_metres(self, x: int, y: int) -> float:
        """Top of whatever stands on tile (x, y): the ground plus its trees or brush, in metres."""
        return self._tile_metres(x, y) + self.vegetation_height(x, y)

    def vegetation_height(self, x: int, y: int) -> float:
        """Metres the trees or brush on tile (x, y) stand above the ground (0 for none)."""
        if self.tree_height and self.terrain[y][x] in VEGETATION_TILES:   # codes may have been changed since
            return self.tree_height[y][x]
        return 0

    def describe(self, pos: tuple) -> str:
        """Short description of a tile for the operator, e.g. "Dense conifers, 38 m tall"."""
        x, y = pos
        name = terrain_name(self.terrain[y][x])
        veg = self.vegetation_height(x, y)
        text = f"{name}, {veg:.0f} m tall" if veg >= 2 else name
        return f"{text} · ground {self._tile_metres(x, y):.0f} m"

    # --- Obstacles: where the drone may fly ---

    def obstacle_tops(self) -> np.ndarray:
        """Top of the ground plus vegetation on every tile, in metres, as [y, x]."""
        rows = [[self._obstacle_metres(x, y) for x in range(self.width)] for y in range(self.height)]
        return np.array(rows, dtype=float).reshape(self.height, self.width)

    # Which tiles are obstacles. The map generator marks peaks (BLOCKING_TILES) for the standard
    # ceiling, config.DRONE_MAX_ALTITUDE, and maps built by hand mark them the same way, so at
    # that ceiling the tile codes decide. A drone given a lower ceiling also treats every tile
    # whose ground plus vegetation (plus min_clearance) is above it as an obstacle (tall
    # conifers on high ground, hilltops); one given a higher ceiling may cross peaks it clears.

    # --- Under the canopy: where the drone can fly between the trunks ---

    def crown_base(self, x: int, y: int) -> float:
        """Metres above the ground where the trees' lowest branches are on tile (x, y) (0: no trees)."""
        if self.terrain[y][x] not in FOREST_TILES:
            return 0.0
        return self.vegetation_height(x, y) * config.CROWN_BASE_SHARE

    def can_fly_under(self, pos: tuple) -> bool:
        """True if tile pos has trees tall enough to fly under (room below the branches)."""
        x, y = pos
        if not self.in_bounds(pos) or self.terrain[y][x] not in FOREST_TILES:
            return False
        return self.crown_base(x, y) - config.CROWN_MARGIN >= config.UNDER_CANOPY_HEIGHT

    def is_clearing(self, pos: tuple) -> bool:
        """True if the drone could drop down to (or climb up from) the ground here: no trees, not blocked."""
        x, y = pos
        return self.in_bounds(pos) and self.terrain[y][x] not in FOREST_TILES and not self.is_blocked(pos)

    def low_blocked_mask(self) -> np.ndarray:
        """
        True where the drone can't go while flying low: every obstacle, and woods too short to fly
        under (it would have to go through the crowns). Tall woods and open ground are fine.
        """
        blocked = self.blocked_mask().copy()
        codes = np.array(self.terrain).reshape(self.height, self.width)
        forest = np.isin(codes, list(FOREST_TILES))
        heights = np.array(self.tree_height, dtype=float).reshape(self.height, self.width) \
            if self.tree_height else np.zeros(codes.shape)
        roomy = heights * config.CROWN_BASE_SHARE - config.CROWN_MARGIN >= config.UNDER_CANOPY_HEIGHT
        blocked |= forest & ~roomy
        return blocked

    def low_flight(self, pos: tuple) -> tuple:
        """
        (lowest, highest, preferred) heights in metres above lake level for flying low at pos
        (which may be between tiles): above the ground or brush by LOW_CLEARANCE, below the
        branches by CROWN_MARGIN, ideally UNDER_CANOPY_HEIGHT above the ground. Each is blended
        from the same nearby tiles, so lowest <= highest wherever each tile allows it.
        """
        def floor(x, y):
            if self.can_fly_under((x, y)):
                return self._tile_metres(x, y) + config.LOW_CLEARANCE
            return self._obstacle_metres(x, y) + config.LOW_CLEARANCE

        def cap(x, y):
            if self.can_fly_under((x, y)):
                return self._tile_metres(x, y) + self.crown_base(x, y) - config.CROWN_MARGIN
            return self._obstacle_metres(x, y) + config.LOW_CLEARANCE + 30.0   # open: no branches above

        lowest, highest = self._blend(floor, pos), self._blend(cap, pos)
        preferred = self._blend(self._tile_metres, pos) + config.UNDER_CANOPY_HEIGHT
        return lowest, max(lowest, highest), min(max(preferred, lowest), max(lowest, highest))

    def canopy_over(self, pos: tuple, altitude: float) -> float:
        """How much tree canopy is above a drone at altitude over pos: 0 (open sky) to 1 (under thick crowns)."""
        def cover(x, y):
            if self.terrain[y][x] not in FOREST_TILES:
                return 0.0
            top = self._obstacle_metres(x, y)
            return min(1.0, max(0.0, (top - altitude) / 6.0))
        return self._blend(cover, pos)

    def blocked_mask(self) -> np.ndarray:
        """True on every tile the drone may never enter, as [y, x] (see is_blocked)."""
        codes = np.array(self.terrain).reshape(self.height, self.width)
        peaks = np.isin(codes, list(BLOCKING_TILES))
        if self.max_altitude == config.DRONE_MAX_ALTITUDE:
            return peaks
        tops = self.obstacle_tops()
        too_high = tops + self.min_clearance > self.max_altitude
        if self.max_altitude > config.DRONE_MAX_ALTITUDE:
            return peaks & too_high
        return peaks | too_high

    def is_blocked(self, pos: tuple) -> bool:
        """True if the drone may never enter tile pos (off the map counts as blocked)."""
        if not self.in_bounds(pos):
            return True
        x, y = pos
        peak = self.terrain[y][x] in BLOCKING_TILES
        if self.max_altitude == config.DRONE_MAX_ALTITUDE:
            return peak
        too_high = self._obstacle_metres(x, y) + self.min_clearance > self.max_altitude
        if self.max_altitude > config.DRONE_MAX_ALTITUDE:
            return peak and too_high
        return peak or too_high

    def blocked_by(self, pos: tuple) -> str:
        """Why the drone can't enter pos, for the operator, e.g. "Dense conifers (310 m)"; "" if it can."""
        if not self.is_blocked(pos):
            return ""
        x, y = pos
        if self.terrain[y][x] in BLOCKING_TILES or not self.vegetation_height(x, y):
            return f"terrain at {self._tile_metres(x, y):.0f} m"
        return f"{terrain_name(self.terrain[y][x]).lower()} reaching {self._obstacle_metres(x, y):.0f} m"

    def safe_step(self, a: tuple, b: tuple) -> bool:
        """
        True if the drone may fly from tile a to the neighbouring tile b: b is not blocked, and a
        diagonal step doesn't clip the corner of a blocked tile beside it.
        """
        if self.is_blocked(b) or max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1:
            return False
        if a[0] != b[0] and a[1] != b[1]:
            return not self.is_blocked((b[0], a[1])) and not self.is_blocked((a[0], b[1]))
        return True

    def ground_altitude(self, pos: tuple) -> float:
        """Height of the ground (or lake surface) in metres above lake level at pos."""
        return self._blend(self._tile_metres, pos)

    def obstacle_altitude(self, pos: tuple) -> float:
        """
        Top of the ground or treetops at pos, in metres. Peaks the drone can't clear count as
        just under its ceiling: it only ever passes beside them, never over them.
        """
        ceiling = self.max_altitude - self.min_clearance

        def top(x, y):
            if self.is_blocked((x, y)):
                return min(self._obstacle_metres(x, y), ceiling)
            return self._obstacle_metres(x, y)
        return self._blend(top, pos)

    def flight_altitude(self, pos: tuple) -> float:
        """
        Height the drone flies at over pos: CRUISE_HEIGHT above the highest ground or trees
        nearby, but never above DRONE_MAX_ALTITUDE, and never closer than MIN_CLEARANCE
        to what is right below it.
        """
        cruise = min(self.clearance_altitude(pos) + self.cruise_height, self.max_altitude)
        return max(cruise, self.obstacle_altitude(pos) + self.min_clearance)

    def safe_altitude(self, *tiles) -> float:
        """
        Lowest height the drone may be at while over any of these tiles: the highest ground or
        treetops among them plus min_clearance. Used as a hard floor (no blending between tiles).
        """
        tops = [self._obstacle_metres(int(round(x)), int(round(y))) for x, y in tiles
                if self.in_bounds((int(round(x)), int(round(y))))]
        return (max(tops) if tops else 0.0) + self.min_clearance

    def clearance_altitude(self, pos: tuple) -> float:
        """
        Height of the highest ground or treetops within LOOKAHEAD_TILES of pos, in metres.
        Flying above this, a drone starts climbing before it reaches a ridge or a tall stand.
        """
        key = (self.version, id(self.elevation), id(self.terrain), id(self.tree_height))
        if self._clearance is None or self._clearance[0] != key:
            r = config.LOOKAHEAD_TILES
            highest = [[max(self._obstacle_metres(nx, ny)
                            for ny in range(max(0, y - r), min(self.height, y + r + 1))
                            for nx in range(max(0, x - r), min(self.width, x + r + 1)))
                        for x in range(self.width)] for y in range(self.height)]
            self._clearance = (key, highest)
        highest = self._clearance[1]
        return self._blend(lambda x, y: highest[y][x], pos)

    def in_bounds(self, pos: tuple) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def clear(self, pos: tuple):
        """
        Make a tile empty, e.g. so the drone never starts on a mountain. A peak that is
        cleared becomes a pass: its ground is lowered to a height the drone can clear.
        """
        x, y = pos
        if self.is_blocked(pos):
            low, high = ELEVATION_RANGE
            lake_level = low + WATER_LEVEL * (high - low)
            top = max(0.0, self.max_altitude - self.min_clearance - self.cruise_height)
            pass_elevation = int(lake_level + top / config.METRES_PER_ELEVATION)
            self.elevation[y][x] = min(self.elevation[y][x], pass_elevation)
            if self._clearance is not None:
                self._clearance = None
        if self.terrain[y][x] != EMPTY:
            self.terrain[y][x] = EMPTY
            if self.tree_height:
                self.tree_height[y][x] = 0
            self.version += 1

    def _open_neighbors(self, pos: tuple):
        x, y = pos
        for dx, dy in DIRECTIONS:
            nx, ny = x + dx, y + dy
            if self.in_bounds((nx, ny)):
                yield (nx, ny)

    def reachable_from(self, pos: tuple, blocked=None) -> set:
        """
        Tiles the drone can fly to from pos without entering a blocked tile or clipping the
        corner of one. blocked: optional blocked_mask() already worked out.
        """
        blocked = self.blocked_mask() if blocked is None else blocked
        seen = {pos}
        stack = [pos]
        while stack:
            cur = stack.pop()
            for n in self._open_neighbors(cur):
                if n in seen or blocked[n[1]][n[0]]:
                    continue
                if n[0] != cur[0] and n[1] != cur[1] and (blocked[cur[1]][n[0]] or blocked[n[1]][cur[0]]):
                    continue
                seen.add(n)
                stack.append(n)
        return seen

    def open_start(self, pos: tuple, min_share: float = MIN_START_AREA_SHARE):
        """
        Clear pos, and if it is walled into a small pocket (less than min_share of
        all open tiles), cut a pass through the fewest blocking tiles to the
        largest open area, so the drone always has room to search.
        """
        if self.is_blocked(pos):   # trees, water and slopes are fine to fly from if low enough
            self.clear(pos)
        blocked = self.blocked_mask()
        open_tiles = {(x, y) for y in range(self.height) for x in range(self.width)
                      if not blocked[y][x]}
        if len(self.reachable_from(pos, blocked)) >= min_share * len(open_tiles):
            return

        # Largest open area.
        largest, unvisited = set(), set(open_tiles)
        while unvisited:
            area = self.reachable_from(unvisited.pop(), blocked)
            unvisited -= area
            if len(area) > len(largest):
                largest = area

        # Cheapest pass (Dijkstra): entering a blocked tile costs 1, open tiles cost 0, and a
        # diagonal step also costs 1 for each blocked corner beside it (those get cleared too).
        cost = {pos: 0}
        came_from = {}
        queue = [(0, pos)]
        cur = pos
        while queue:
            c, cur = heapq.heappop(queue)
            if c > cost[cur]:
                continue
            if cur in largest:
                break
            for n in self._open_neighbors(cur):
                step = 1 if blocked[n[1]][n[0]] else 0
                if n[0] != cur[0] and n[1] != cur[1]:
                    step += int(blocked[cur[1]][n[0]]) + int(blocked[n[1]][cur[0]])
                if c + step < cost.get(n, float("inf")):
                    cost[n] = c + step
                    came_from[n] = cur
                    heapq.heappush(queue, (c + step, n))

        path = []
        while cur != pos:
            path.append(cur)
            cur = came_from[cur]
        path.append(pos)
        for a, b in zip(path, path[1:]):          # clear the pass, and any corner a diagonal would clip
            if self.is_blocked(a):
                self.clear(a)
            if a[0] != b[0] and a[1] != b[1]:
                for corner in ((a[0], b[1]), (b[0], a[1])):
                    if self.is_blocked(corner):
                        self.clear(corner)

    def to_nav_grid(self) -> Grid:
        """Convert the terrain into the 0/1 occupancy grid navigation expects."""
        grid = Grid(self.width, self.height, obstacle_ratio=0.0)
        grid.grid = self.blocked_mask().astype(int)
        return grid
