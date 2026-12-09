"""
Natural-looking terrain: mountain ranges, valleys carved by rivers, rivers that run
downhill into lakes or off the map, and forests where it's wet. No pygame here.

The steps loosely follow how real landscapes form:
  1. Rolling ground from layered noise, bent ("warped") so nothing lines up on a grid.
  2. One or two mountain ranges: sharp ridges along long, curving chains.
  3. Water: fill dips the way rain would, then follow it downhill to see where it gathers.
  4. Rivers where enough water gathers, cutting valleys as they go.
  5. Lakes in the lowest basins and in deep dips; forests where the ground is wet.
  6. What people add: fields on dry, flat lowland and hiking trails that wind between
     the map edge, lake shores and the foot of the mountains.

generate(width, height, seed) returns heights (0 = lowest, 1 = highest) and water masks;
world.TerrainMap turns them into tile codes.
"""

import heapq
import math

import numpy as np

# --- Shape of the land ---
BASE_CELL = 0.45          # size of the broad hills and basins, as a share of the map's shorter side
OCTAVES = 5               # layers of finer and finer detail on top of the broad shape
ROUGHNESS = 0.5           # how much each finer layer adds (0.5: half as much as the one before)
WARP = 0.18               # how strongly the ground is bent, as a share of the map's shorter side

# --- Mountain ranges ---
RANGES = (1, 2)           # how many ranges a map gets (fewest, most)
RANGE_WIDTH = 0.12        # half-width of a range, as a share of the map's shorter side
RANGE_HEIGHT = 0.85       # how tall ranges stand above the rolling ground
RIDGE_CELL = 0.16         # size of the ridges and peaks along a range
HEIGHT_CURVE = 2.2        # above 1: lowlands stay gentle and only the mountains rise steeply

# --- Water ---
LAKE_SHARE = (0.025, 0.045) # share of the map under lakes (a random amount in this range)
RIVER_TILES = 110         # a tile becomes river once this many tiles drain through it (on a 50 x 40 map;
                          # bigger maps need more, but less than in proportion, so they still get rivers)
RIVER_MIN_TILES = 14      # ...and never fewer than this many tiles (small maps)
WIDE_RIVER = 6.0          # a river carrying this many times the river amount is two tiles wide
VALLEY_DEPTH = 0.12       # how deep the biggest river cuts its valley (share of the height range)
VALLEY_WIDTH = 2.2        # tiles: how far a valley spreads from its river
LAKE_DEPTH = 0.03         # a dip this deep (share of the height range) becomes a mountain lake
LAKE_MIN_TILES = 4        # ...if it covers at least this many tiles

# --- Forests ---
FOREST_SHARE = 0.34       # roughly this share of open ground is forest
FOREST_NEAR_WATER = 0.3   # how much forests favor wet ground by water (0: anywhere, 1: only along water)
WOODLAND_CELL = 0.3       # size of the big woods that grow away from water, as a share of the map's shorter side
WET_NEAR_WATER = 4.0      # tiles: ground this close to water is wetter (and greener)

# --- Fields ---
FIELD_SHARE = 0.35        # roughly this share of open lowland is fields (bare earth, mud)
FIELD_MAX_RISE = 0.2      # fields only on ground below this share of the way from lake level to the top
FIELD_CELL = 0.10         # size of a field patch, as a share of the map's shorter side

# --- Hiking trails ---
TRAILS_PER_TILES = 700    # one trail per this many tiles (at least one, at most MAX_TRAILS)
MAX_TRAILS = 6
TRAIL_SLOPE_COST = 60.0   # how much steep ground puts a trail off (it winds around instead)
TRAIL_FOREST_COST = 0.8   # trails like forest a little (shade)
TRAIL_RIVER_COST = 8.0    # crossing a river costs this much (a bridge or ford): trails cross rarely
TRAIL_REUSE_COST = 0.25   # walking an existing trail is cheap, so trails join into a network
TRAIL_WOBBLE = 1.4        # random cost noise so trails meander instead of running dead straight
TRAIL_EDGE_COST = 6.0     # extra cost near the map edge, so trails head inland instead of hugging it

NEIGHBORS = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def _noise(rng, shape, cell: float) -> np.ndarray:
    """Smooth random values (0 to 1) varying over about `cell` tiles."""
    h, w = shape
    cell = max(cell, 1.0)
    gh, gw = int(h / cell) + 3, int(w / cell) + 3
    lattice = rng.random((gh, gw))
    ys = np.arange(h) / cell
    xs = np.arange(w) / cell
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    fy, fx = ys - y0, xs - x0
    sy = fy * fy * (3 - 2 * fy)                    # smoothstep: no visible grid lines
    sx = fx * fx * (3 - 2 * fx)
    a = lattice[np.ix_(y0, x0)]
    b = lattice[np.ix_(y0, x0 + 1)]
    c = lattice[np.ix_(y0 + 1, x0)]
    d = lattice[np.ix_(y0 + 1, x0 + 1)]
    top = a + (b - a) * sx[None, :]
    bottom = c + (d - c) * sx[None, :]
    return top + (bottom - top) * sy[:, None]


def _fractal(rng, shape, cell: float, octaves: int = OCTAVES, roughness: float = ROUGHNESS) -> np.ndarray:
    """Layered noise: broad shapes with finer detail on top. Roughly 0 to 1."""
    total, amplitude, weight = np.zeros(shape), 1.0, 0.0
    for _ in range(octaves):
        total += amplitude * _noise(rng, shape, cell)
        weight += amplitude
        amplitude *= roughness
        cell /= 2
    return total / weight


def _sample(field: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """field at fractional positions (bilinear), clamped to the edges."""
    h, w = field.shape
    ys = np.clip(ys, 0, h - 1)
    xs = np.clip(xs, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = ys - y0, xs - x0
    top = field[y0, x0] * (1 - fx) + field[y0, x1] * fx
    bottom = field[y1, x0] * (1 - fx) + field[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def _blur(field: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur (separable), edges clamped."""
    if radius <= 0:
        return field
    r = int(math.ceil(radius * 2.5))
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / radius) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(field, r, mode="edge")
    rows = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 1, padded)
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, rows)


def _slope(field: np.ndarray) -> np.ndarray:
    """How steep the ground is at each tile (height change per tile). Works on maps of any size."""
    h, w = field.shape
    dy = np.gradient(field, axis=0) if h > 1 else np.zeros_like(field)
    dx = np.gradient(field, axis=1) if w > 1 else np.zeros_like(field)
    return np.hypot(dx, dy)


def _normalize(field: np.ndarray) -> np.ndarray:
    low, high = field.min(), field.max()
    return (field - low) / (high - low) if high > low else np.zeros_like(field)


def _mountain_ranges(rng, shape) -> np.ndarray:
    """
    Height added by mountain ranges: long curving chains of sharp ridges.
    Each range runs most of the way across the map along a random, gently bending line.
    """
    h, w = shape
    side = min(h, w)
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    ridges = 1 - np.abs(2 * _fractal(rng, shape, RIDGE_CELL * side, octaves=4) - 1)   # sharp crests
    ridges = ridges ** 2
    total = np.zeros(shape)
    for _ in range(rng.integers(RANGES[0], RANGES[1] + 1)):
        angle = rng.uniform(0, math.pi)
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        dx, dy = math.cos(angle), math.sin(angle)
        along = (xs - cx) * dx + (ys - cy) * dy           # distance along the range's line
        across = -(xs - cx) * dy + (ys - cy) * dx         # distance from it
        bend = (_fractal(rng, shape, 0.5 * side, octaves=2) - 0.5) * 0.5 * side
        across = across + bend                            # the range curves instead of running straight
        width = RANGE_WIDTH * side * rng.uniform(0.8, 1.3)
        length = 0.5 * math.hypot(h, w) * rng.uniform(0.5, 0.9)
        core = np.exp(-(across / width) ** 2)             # strongest along the line
        ends = 1 / (1 + np.exp((np.abs(along) - length) / (0.15 * length)))   # tapers off at both ends
        strength = rng.uniform(0.75, 1.0)
        total = np.maximum(total, strength * core * ends * (0.35 + 0.65 * ridges))
    return total


def _fill_depressions(height: np.ndarray, sinks: np.ndarray):
    """
    Priority-flood: raise every dip to the level where water would spill out, so
    water can always run downhill to the map edge or a lake (sinks). A tiny slope is
    kept across filled flats so the water still knows which way to go.
    Returns (filled heights, order the tiles were reached in, from lowest outward).
    """
    h, w = height.shape
    filled = height.copy()
    done = np.zeros((h, w), dtype=bool)
    queue = []
    for y in range(h):
        for x in range(w):
            if sinks[y, x] or y in (0, h - 1) or x in (0, w - 1):
                heapq.heappush(queue, (filled[y, x], y, x))
                done[y, x] = True
    order = []
    epsilon = 1e-6
    while queue:
        level, y, x = heapq.heappop(queue)
        order.append((y, x))
        for dx, dy in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not done[ny, nx]:
                done[ny, nx] = True
                filled[ny, nx] = max(filled[ny, nx], level + epsilon)
                heapq.heappush(queue, (filled[ny, nx], ny, nx))
    return filled, order


def _drainage(filled: np.ndarray, order, sinks: np.ndarray):
    """
    Where each tile's water goes (its lowest neighbor), and how many tiles drain
    through each tile (counting itself).
    """
    h, w = filled.shape
    down = {}
    for y, x in order:
        if sinks[y, x]:
            continue
        best, best_level = None, filled[y, x]
        for dx, dy in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                drop = (filled[y, x] - filled[ny, nx]) / (1.4142 if dx and dy else 1.0)
                if filled[ny, nx] < best_level and (best is None or drop > best[0]):
                    best, best_level = (drop, ny, nx), filled[ny, nx]
        if best is not None:
            down[(y, x)] = (best[1], best[2])
    flow = np.ones((h, w))
    for y, x in reversed(order):                          # highest first: water runs down
        if (y, x) in down:
            ny, nx = down[(y, x)]
            flow[ny, nx] += flow[y, x]
    return down, flow


def _distance_to(mask: np.ndarray) -> np.ndarray:
    """Tiles from each tile to the nearest True tile (8-connected steps)."""
    h, w = mask.shape
    dist = np.full((h, w), np.inf)
    frontier = list(zip(*np.nonzero(mask)))
    for y, x in frontier:
        dist[y, x] = 0
    step = 0
    while frontier:
        step += 1
        nxt = []
        for y, x in frontier:
            for dx, dy in NEIGHBORS:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] == np.inf:
                    dist[ny, nx] = step
                    nxt.append((ny, nx))
        frontier = nxt
    return dist


def _route(cost: np.ndarray, start: tuple, goals: set):
    """Cheapest 8-connected path from start to any goal tile, as a list of (y, x), or None."""
    h, w = cost.shape
    best = {start: 0.0}
    came = {}
    queue = [(0.0, start)]
    while queue:
        d, here = heapq.heappop(queue)
        if here in goals:
            path = [here]
            while path[-1] != start:
                path.append(came[path[-1]])
            return path[::-1]
        if d > best[here]:
            continue
        y, x = here
        for dx, dy in NEIGHBORS:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or not np.isfinite(cost[ny, nx]):
                continue
            step = (cost[y, x] + cost[ny, nx]) / 2 * (1.4142 if dx and dy else 1.0)
            if d + step < best.get((ny, nx), np.inf):
                best[(ny, nx)] = d + step
                came[(ny, nx)] = here
                heapq.heappush(queue, (d + step, (ny, nx)))
    return None


def _trails(rng, land, lake, river, forest, limit: float, water_level: float):
    """
    Hiking trails: each starts at a trailhead on the map edge and winds to a lake shore,
    the foot of the mountains, or another trailhead, avoiding steep ground.
    Returns (mask of trail tiles, list of trails, each a list of (x, y) tiles).
    """
    h, w = land.shape
    walkable = ~lake & (land < limit)
    if walkable.sum() < 4 or min(h, w) < 4:
        return np.zeros((h, w), dtype=bool), []
    slope = _slope(land)
    cost = 1 + TRAIL_SLOPE_COST * slope + TRAIL_WOBBLE * _fractal(rng, (h, w), 3, octaves=2)
    cost = np.where(forest, cost * TRAIL_FOREST_COST, cost)
    cost = np.where(river, cost + TRAIL_RIVER_COST, cost)
    ys, xs = np.mgrid[0:h, 0:w]
    from_edge = np.minimum(np.minimum(ys, h - 1 - ys), np.minimum(xs, w - 1 - xs))
    cost = cost + TRAIL_EDGE_COST * (from_edge < 3)
    cost = np.where(walkable, cost, np.inf)

    edge = np.zeros((h, w), dtype=bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    heads = list(zip(*np.nonzero(edge & walkable & ~river)))
    near_lake = np.zeros((h, w), dtype=bool)
    for ddx, ddy in NEIGHBORS:
        near_lake |= np.roll(np.roll(lake, ddy, axis=0), ddx, axis=1)
    shores = list(zip(*np.nonzero(near_lake & walkable & ~river)))
    rise = (land - water_level) / max(limit - water_level, 1e-9)
    foothills = list(zip(*np.nonzero(walkable & ~river & (rise > 0.6))))
    if not heads:
        return np.zeros((h, w), dtype=bool), []

    count = int(min(MAX_TRAILS, max(1, round(h * w / TRAILS_PER_TILES))))
    trail = np.zeros((h, w), dtype=bool)
    paths = []
    far = 0.3 * min(h, w)
    for _ in range(count * 3):                     # a few spare tries for trails that can't be routed
        if len(paths) >= count:
            break
        start = heads[rng.integers(len(heads))]
        kinds = [k for k in (shores, foothills, heads) if k]
        options = kinds[rng.integers(len(kinds))]
        goals = {g for g in options if math.hypot(g[0] - start[0], g[1] - start[1]) >= far}
        if not goals:
            continue
        # Aim for one goal (picked at random) so trails spread out over the map.
        goal = sorted(goals)[rng.integers(len(goals))]
        path = _route(np.where(trail, np.minimum(cost, TRAIL_REUSE_COST), cost), start, {goal})
        if path is None or len(path) < 3:
            continue
        for y, x in path:
            trail[y, x] = True
        paths.append([(int(x), int(y)) for y, x in path])
    return trail, paths


def generate(width: int, height: int, seed: int, water_level: float, trail_limit: float = 1.0,
             forest_share: float = FOREST_SHARE, fields: bool = True, trails: bool = True):
    """
    Make a landscape. water_level: height (0-1) below which basins hold lakes.
    trail_limit: height (0-1) trails never climb above (e.g. ground the drone can't clear).
    forest_share: roughly this share of open ground is forest (the rest is grass and fields).
    fields, trails: False leaves out fields (bare earth and mud) or hiking trails.

    Returns a dict of [height][width] arrays:
        height  0-1 ground height (lake tiles: the lake's surface)
        lake    True for lake tiles
        river   True for river tiles
        forest  True where trees grow
        stature 0-1 how tall the trees are (0 where there are none)
        field   True for fields (bare earth)
        trail   True for hiking trail tiles
        moisture 0-1 wetness (greener near water)
    and "trails": a list of trails, each a list of (x, y) tiles in walking order.
    """
    rng = np.random.default_rng(seed)
    shape = (height, width)
    side = min(width, height)

    # 1. Rolling ground, warped so hills and basins have natural, irregular shapes.
    ys, xs = np.mgrid[0:height, 0:width].astype(float)
    warp_y = (_fractal(rng, shape, 0.5 * side, octaves=3) - 0.5) * 2 * WARP * side
    warp_x = (_fractal(rng, shape, 0.5 * side, octaves=3) - 0.5) * 2 * WARP * side
    base = _fractal(rng, shape, BASE_CELL * side)
    ground = _sample(base, ys + warp_y, xs + warp_x)
    ground = _normalize(ground) * 0.55

    # 2. Mountain ranges on top.
    land = _normalize(ground + RANGE_HEIGHT * _mountain_ranges(rng, shape))

    # Set the lake level so lakes cover a sensible share of the map, not half of it:
    # stretch the heights so that share of tiles sits below water_level.
    share = rng.uniform(*LAKE_SHARE)
    shore = np.quantile(land, share)
    if 0 < shore < 1:
        land = np.where(land < shore, land / shore * water_level,
                        water_level + (land - shore) / (1 - shore) * (1 - water_level))
    # Gentle lowlands, steep mountains: only the high ranges stand well above the rest.
    rise = np.clip((land - water_level) / (1 - water_level), 0, 1)
    land = np.where(land < water_level, land, water_level + (1 - water_level) * rise ** HEIGHT_CURVE)

    # 3. Water: lakes sit in the lowest basins; everything else drains to them or off the map.
    lake = land < water_level
    filled, order = _fill_depressions(land, lake)
    down, flow = _drainage(filled, order, lake)

    # 4. Rivers where enough water gathers. They cut valleys that widen downstream.
    threshold = max(RIVER_MIN_TILES, RIVER_TILES * (width * height / 2000) ** 0.6)
    river = (flow >= threshold) & ~lake
    if river.any():
        strength = np.where(river, np.sqrt(flow / flow[river].max()), 0.0)
        valley = _blur(strength, VALLEY_WIDTH)
        valley = valley / valley.max() if valley.max() > 0 else valley
        # Valleys never dig below lake level, so carving doesn't flood the map with new lakes.
        land = np.where(lake, land, np.maximum(land - VALLEY_DEPTH * valley, water_level + 0.005))
        # Keep each river flowing downhill after carving: never higher than the tile above it.
        for y, x in reversed(order):
            if river[y, x] and (y, x) in down:
                ny, nx = down[(y, x)]
                if not lake[ny, nx]:
                    land[ny, nx] = min(land[ny, nx], land[y, x] - 1e-4)   # always a little downhill
        # Big rivers are two tiles wide: widen onto the lower side of each wide stretch.
        for y, x in zip(*np.nonzero(river & (flow >= WIDE_RIVER * threshold))):
            best = None
            for dx, dy in NEIGHBORS[1::2]:                 # straight neighbors only
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and not river[ny, nx] and not lake[ny, nx]:
                    if best is None or land[ny, nx] < land[best]:
                        best = (ny, nx)
            if best is not None:
                river[best] = True
                land[best] = land[y, x]                    # level with the river beside it, so it flows on

    # 5. Mountain lakes: dips deep enough that water would pool before spilling out.
    filled, _ = _fill_depressions(land, lake)
    pool = (filled - land > LAKE_DEPTH) & ~lake & ~river
    if pool.any():
        seen = np.zeros(shape, dtype=bool)
        for y, x in zip(*np.nonzero(pool)):
            if seen[y, x]:
                continue
            group, stack = [], [(y, x)]
            seen[y, x] = True
            while stack:
                cy, cx = stack.pop()
                group.append((cy, cx))
                for dx, dy in NEIGHBORS:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and pool[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(group) >= LAKE_MIN_TILES:
                for cy, cx in group:
                    lake[cy, cx] = True
                    land[cy, cx] = filled[cy, cx]           # flat surface at the spill level

    # 6. Wetness: near water, low ground, and some broad wet and dry patches.
    water = lake | river
    near = np.exp(-_distance_to(water) / WET_NEAR_WATER) if water.any() else np.zeros(shape)
    patches = _fractal(rng, shape, 0.35 * side, octaves=3)
    moisture = np.clip(0.45 * near + 0.25 * (1 - land) + 0.45 * (patches - 0.2), 0, 1)

    # 7. Forests: some along wet ground by water, most in big woods anywhere on the land
    #    (woodland), with ragged edges (grain), thinning out up the mountains.
    grain = _fractal(rng, shape, 0.12 * side, octaves=2)
    woodland = _normalize(_fractal(rng, shape, WOODLAND_CELL * side, octaves=3))
    growth = (FOREST_NEAR_WATER * moisture + (1 - FOREST_NEAR_WATER) * woodland
              + 0.35 * grain - 0.9 * np.clip(land - 0.6, 0, 1))
    open_ground = ~water
    if open_ground.any():
        cutoff = np.quantile(growth[open_ground], 1 - forest_share)
        forest = (growth >= cutoff) & open_ground if forest_share > 0 else np.zeros(shape, dtype=bool)
    else:
        forest = np.zeros(shape, dtype=bool)

    # Trees grow tallest in old, wet lowland stands and get shorter up the slopes.
    stands = _fractal(rng, shape, 0.2 * side, octaves=3)
    stature = np.clip(0.55 * _normalize(stands) + 0.3 * moisture
                      + 0.3 * (1 - rise_of(land, water_level)) - 0.15, 0, 1)
    stature = np.where(forest, stature, 0.0)

    # 8. Fields: patches of dry, flat lowland that isn't forest or water.
    flat = 1 - np.clip(_slope(land) * 20, 0, 1)
    farmland = (_fractal(rng, shape, FIELD_CELL * side, octaves=2) + 0.4 * flat
                - 0.5 * moisture)
    lowland = ~water & ~forest & (rise_of(land, water_level) < FIELD_MAX_RISE)
    if fields and lowland.any():
        cutoff = np.quantile(farmland[lowland], 1 - FIELD_SHARE)
        field = lowland & (farmland >= cutoff)
    else:
        field = np.zeros(shape, dtype=bool)

    # 9. Hiking trails.
    if trails:
        trail, paths = _trails(rng, land, lake, river, forest, trail_limit, water_level)
    else:
        trail, paths = np.zeros(shape, dtype=bool), []
    field &= ~trail

    return {"height": land, "lake": lake, "river": river, "forest": forest, "stature": stature,
            "field": field, "trail": trail, "trails": paths, "moisture": moisture}


def rise_of(land: np.ndarray, water_level: float) -> np.ndarray:
    """How far up from lake level (0) to the highest possible ground (1) each tile is."""
    return np.clip((land - water_level) / (1 - water_level), 0, 1)
