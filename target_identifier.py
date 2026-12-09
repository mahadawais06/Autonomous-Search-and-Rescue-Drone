"""
Target identification: drone FOV, visibility, and object classification.

Grid format matches the terrain map (world.py):
  - grid is a list of rows (or a numpy array), indexed grid[y][x]
  - each cell holds a tile code (int), or any object with an .icon_num tile code
Positions are (x, y): x = column, y = row.
"""

import math
import random

# Tile codes (used by world.py and renderer.py)
EMPTY = 0               # any code not listed here also counts as empty
TREE = 1
MOUNTAIN = 2
BIG_MOUNTAIN = 3        # top-left tile of a 2x2 mountain
BIG_MOUNTAIN_PART = 4   # other three tiles of a 2x2 mountain
WATER = 5
SAND = 6
MOUNTAIN_TOP = 7        # ground too high for the drone to fly over
FIELD = 8               # bare earth: a field or meadow gone to mud
TRAIL = 9               # hiking trail
BRUSH = 10              # low brush and shrubs (1-3 m)
CONIFER = 11            # dense conifers: tall, closed canopy (TREE is open deciduous forest)

# Vegetation the drone has to see through and fly over. Each kind has a name for the
# operator, a height range in metres (world.py picks a height per tile inside it), and how
# much of the camera's view one tile of it lets through (0 hides everything, 1 hides nothing).
# "cover" is how well it hides a person standing in it (used for the chance of spotting them).
VEGETATION = {
    EMPTY:   {"name": "Open grassland",   "height": (0, 1),   "see_through": 1.00, "cover": 1.00},
    BRUSH:   {"name": "Low brush",        "height": (1, 3),   "see_through": 0.85, "cover": 0.80},
    TREE:    {"name": "Deciduous forest", "height": (8, 25),  "see_through": 0.50, "cover": 0.60},
    CONIFER: {"name": "Dense conifers",   "height": (20, 45), "see_through": 0.30, "cover": 0.35},
}
VEGETATION_TILES = {BRUSH, TREE, CONIFER}   # tiles with plants that stand above the ground
FOREST_TILES = {TREE, CONIFER}              # tiles with trees (shelter, tree density)
TERRAIN_NAMES = {EMPTY: "Open grassland", BRUSH: "Low brush", TREE: "Deciduous forest",
                 CONIFER: "Dense conifers", MOUNTAIN: "Rocky slope", MOUNTAIN_TOP: "Peak",
                 BIG_MOUNTAIN: "Rocky slope", BIG_MOUNTAIN_PART: "Rocky slope", WATER: "Water",
                 SAND: "Beach", FIELD: "Bare field", TRAIL: "Hiking trail"}


def terrain_name(tile) -> str:
    """What the operator calls this terrain, e.g. "Dense conifers"."""
    return TERRAIN_NAMES.get(tile, "Open grassland")

# Every kind of mountain tile (used for terrain weights and priors).
MOUNTAIN_TILES = {MOUNTAIN, MOUNTAIN_TOP, BIG_MOUNTAIN, BIG_MOUNTAIN_PART}

# Only the very tips of mountains are off-limits: the ground there is higher than the drone
# can fly (config.DRONE_MAX_ALTITUDE), so it goes around; nobody is ever placed there, and
# they block the drone's view. Ordinary mountain tiles can be flown over, searched, and a
# person (most likely a climber or hiker) can be on them.
BLOCKING_TILES = {MOUNTAIN_TOP}

# Visibility rules
TREE_FACTOR = 0.5         # each tree in the way halves visibility
IDENTIFY_THRESHOLD = 75   # at or above: true type is reported
DETECT_THRESHOLD = 25     # at or above: reported as UNKNOWN

# PBI-16: how likely a lost person is to be on each terrain type
# Bigger number = more likely. These are guesses we can tune later.
TERRAIN_PRIORS = {
    EMPTY: 1.0,      # open ground
    SAND: 0.8,       # beach near water
    WATER: 0.5,      # people are less likely to be in the water
    TREE: 1.2,       # people often get lost in the forest
    CONIFER: 1.2,
    BRUSH: 1.1,
    MOUNTAIN: 0.4,   # hard to reach
    FIELD: 0.9,      # open, easy to cross
    TRAIL: 1.3,      # most people stay on or near a trail
}

DRONE_TREE_MULTIPLIERS = {
    "STANDARD": 1.0,   # each tree halves visibility (0.5)
    "THERMAL": 1.6,    # each tree keeps 80% of visibility (0.8)
}
DEFAULT_DRONE_TYPE = "STANDARD"

# How the weather changes what the drone can see: (how many tiles its camera cone reaches,
# share of visibility left). Looking straight down at its own tile always works.
WEATHER_EFFECTS = {
    "CLEAR": (5, 1.00),
    "RAIN":  (5, 0.85),   # rain on the lens: open ground is still clear, under trees it's much harder
    "FOG":   (3, 0.80),   # it can't see far
    "NIGHT": (4, 0.75),   # only as far as its lights reach, and dimmer: trees hide almost everything
}


def weather_effects(weather: str) -> tuple:
    """(cone reach in tiles, share of visibility left) for this weather; unknown weather is clear."""
    return WEATHER_EFFECTS.get(weather, WEATHER_EFFECTS["CLEAR"])



WEATHER_LABELS = {"CLEAR": "Clear", "RAIN": "Rain", "FOG": "Fog", "NIGHT": "Night"}


def weather_label(weather: str) -> str:
    """The weather's name for the panel and the log, e.g. "Fog"."""
    return WEATHER_LABELS.get(weather, "Clear")


def weather_reach_text(weather: str) -> str:
    """What the weather lets the drone see, for the panel, e.g. "3 tiles · 80%"."""
    depth, clarity = weather_effects(weather)
    return f"Sees {depth} tiles · {round(clarity * 100)}% clear"

DIRECTIONS = {
    "N":  (0, -1),
    "NE": (1, -1),
    "E":  (1, 0),
    "SE": (1, 1),
    "S":  (0, 1),
    "SW": (-1, 1),
    "W":  (-1, 0),
    "NW": (-1, -1),
}

# Headings in order around the compass, starting east and turning clockwise
# (y grows downward on the map, so +90 degrees points south).
COMPASS = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]

DEFAULT_OBJECT_COUNTS = {"PERSON": 1, "ANIMAL": 8, "ROCK": 8}   # on a 50 x 40 map (see object_counts)
OBJECT_COUNT_AREA = 2000   # tiles the default counts are for

# Where foxes and rocks tend to be. Bigger number = likelier; terrain not listed uses "other".
OBJECT_TERRAIN = {
    "ANIMAL": {TREE: 2.0, CONIFER: 2.0, BRUSH: 1.8, FIELD: 1.5, WATER: 0.0, "other": 1.0},    # foxes: woods and meadows, never in a lake
    "ROCK":   {MOUNTAIN: 3.0, SAND: 1.5, "other": 1.0},              # boulders: most common on the slopes
}


def object_counts(width: int, height: int) -> dict:
    """
    How many of each object to place on a map this size: DEFAULT_OBJECT_COUNTS on a 50 x 40
    map, more on bigger maps and fewer on smaller ones (always one person, at least 3 of the rest).
    """
    scale = math.sqrt(width * height / OBJECT_COUNT_AREA)
    return {kind: n if is_person(kind) else max(3, round(n * scale))
            for kind, n in DEFAULT_OBJECT_COUNTS.items()}

# Kinds of missing person. "PERSON" in counts is replaced by one of these at random.
# Bigger number = this kind of person is more likely to be on that terrain.
# Everyone can be on a mountain; climbers and hikers are much likelier to be.
PERSON_TYPE_WEIGHTS = {
    # MOUNTAIN_TOP is 0 for everyone: the very tip of a mountain is a no-person zone.
    "CLIMBER": {EMPTY: 0.4, TREE: 0.5, CONIFER: 0.4, BRUSH: 0.4, SAND: 0.2, WATER: 0.05, MOUNTAIN: 4.0, MOUNTAIN_TOP: 0.0,
                FIELD: 0.3, TRAIL: 0.8},
    "HIKER":   {EMPTY: 0.8, TREE: 1.3, CONIFER: 1.2, BRUSH: 1.0, SAND: 0.3, WATER: 0.1, MOUNTAIN: 2.0, MOUNTAIN_TOP: 0.0,
                FIELD: 0.5, TRAIL: 3.0},
    "SWIMMER": {EMPTY: 0.4, TREE: 0.2, CONIFER: 0.15, BRUSH: 0.3, SAND: 1.5, WATER: 3.0, MOUNTAIN: 0.05, MOUNTAIN_TOP: 0.0,
                FIELD: 0.3, TRAIL: 0.4},
    "TOURIST": {EMPTY: 1.0, TREE: 1.2, CONIFER: 1.0, BRUSH: 1.1, SAND: 0.8, WATER: 0.5, MOUNTAIN: 0.2, MOUNTAIN_TOP: 0.0,
                FIELD: 0.9, TRAIL: 2.0},
}

# Height each kind of person prefers: (favorite height, spread), both as a share of the
# elevation range (0 = lowest ground, 1 = highest peak). A wider spread cares less about height.
PERSON_ELEVATION = {
    "CLIMBER": (0.85, 0.20),   # as high up the mountains as they can get
    "HIKER":   (0.70, 0.18),   # high ground: hills and the lower slopes of mountains
    "SWIMMER": (0.15, 0.20),
    "TOURIST": (0.35, 0.30),
}
PERSON_TYPES = set(PERSON_TYPE_WEIGHTS) | {"PERSON"}


def is_person(obj_type) -> bool:
    """True for any kind of missing person."""
    return obj_type in PERSON_TYPES


def terrain_weight(tile: int, person_type: str) -> float:
    """How likely this kind of person is to be on this terrain. Big mountains count as mountains."""
    table = PERSON_TYPE_WEIGHTS.get(person_type)
    if table is None:
        return 1.0
    if tile in MOUNTAIN_TILES and tile not in table:
        tile = MOUNTAIN
    return table.get(tile, table[EMPTY])


def elevation_weight(height: float, person_type: str) -> float:
    """
    How likely this kind of person is to be at this height (0 to 1): 1 at their
    favorite height, falling off smoothly (a bell curve) above and below it.
    height is a share of the elevation range (0 = lowest, 1 = highest).
    """
    if person_type not in PERSON_ELEVATION:
        return 1.0
    favorite, spread = PERSON_ELEVATION[person_type]
    return math.exp(-0.5 * ((height - favorite) / spread) ** 2)


def person_weight(grid, pos: tuple, person_type: str, height: float = None) -> float:
    """
    How likely this kind of person is to be on pos, from its terrain and,
    if height is given (0 to 1), its elevation.
    """
    weight = terrain_weight(get_cell(grid, pos), person_type)
    if height is not None:
        weight *= elevation_weight(height, person_type)
    return weight


def object_weight(tile: int, obj_type: str) -> float:
    """How likely an object (not a person) is to be on this terrain (see OBJECT_TERRAIN)."""
    table = OBJECT_TERRAIN.get(obj_type)
    if table is None:
        return 1.0
    if tile in MOUNTAIN_TILES and tile not in table:
        tile = MOUNTAIN
    return table.get(tile, table["other"])


def get_cell(grid, pos: tuple) -> int:
    """Return the tile code at (x, y). Works with ints or Tile objects."""
    x, y = pos
    cell = grid[y][x]
    return getattr(cell, "icon_num", cell)


def get_grid_size(grid) -> tuple:
    """Return (width, height) of a grid stored as rows."""
    height = len(grid)
    width = len(grid[0]) if height > 0 else 0
    return width, height


def heading_from_move(prev: tuple, cur: tuple, last_heading: str) -> str:
    """
    Return the drone's heading after moving from prev to cur.

    The heading is the direction of the move, including diagonals
    (e.g. moving down and right gives "SE").
    If the drone did not move, keep the last heading.
    """
    dx, dy = cur[0] - prev[0], cur[1] - prev[1]
    step = ((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))

    if step == (0, 0):
        return last_heading

    for name, direction in DIRECTIONS.items():
        if direction == step:
            return name
    return last_heading


def smoothed_heading(last_step, step: tuple, last_heading: str) -> str:
    """
    Return a heading that follows the last two moves combined.

    Paths often zig-zag between a straight and a diagonal step (E, SE, E, SE).
    Facing each single step would make the cone flip back and forth, so the
    drone faces the direction of the two steps added together instead:
    E + SE points between them and rounds to SE, which stays steady.
    A turn (E then N) gives the in-between heading (NE) for one step.

    Args:
        last_step: (dx, dy) of the previous move, or None for the first move.
        step: (dx, dy) of this move.
        last_heading: Heading to keep if the drone did not move.
    """
    if step == (0, 0):
        return last_heading
    if last_step is not None:
        combined = (last_step[0] + step[0], last_step[1] + step[1])
        if combined != (0, 0):
            return heading_toward((0, 0), combined)
    return heading_from_move((0, 0), step, last_heading)


def heading_toward(drone_pos: tuple, target: tuple) -> str:
    """
    Return the heading (one of 8) that best faces the target.

    Each heading covers a 45-degree slice of the compass; the target's
    direction is rounded to the nearest one. If the target is the drone's
    own tile, "S" is returned.
    """
    dx = target[0] - drone_pos[0]
    dy = target[1] - drone_pos[1]

    if dx == 0 and dy == 0:
        return "S"

    angle = math.atan2(dy, dx)
    sector = round(angle / (math.pi / 4)) % 8
    return COMPASS[sector]


def is_diagonal(heading: str) -> bool:
    dx, dy = DIRECTIONS[heading]
    return dx != 0 and dy != 0


def get_fov_cells(drone_pos: tuple, heading: str, grid_size: tuple,
                  depth: int = 5, half_width: int = 2) -> list:
    """
    Return cells (x, y) inside the drone's cone-shaped FOV, nearest first.

    The cone holds the cells strictly within 45 degrees of the heading,
    up to `depth` steps away and at most `half_width` cells to either side
    of the center line. With the defaults, cardinal and diagonal cones
    both cover 19 cells on an open map.

    Args:
        drone_pos: (x, y) of the drone.
        heading: "N", "NE", "E", "SE", "S", "SW", "W", or "NW".
        grid_size: (width, height) of the grid.
        depth: Maximum number of cells forward.
        half_width: Maximum cone width on either side of its center.
    """
    if heading not in DIRECTIONS:
        raise ValueError("Heading must be one of " + ", ".join(DIRECTIONS))

    x, y = drone_pos
    width, height = grid_size
    dx, dy = DIRECTIONS[heading]

    candidates = []

    if not is_diagonal(heading):
        # Straight cone: rows that widen by one cell per step, up to half_width.
        perp_x, perp_y = -dy, dx
        for distance in range(1, depth + 1):
            cone_width = min(distance - 1, half_width)
            center_x = x + dx * distance
            center_y = y + dy * distance
            for offset in range(-cone_width, cone_width + 1):
                candidates.append((center_x + perp_x * offset,
                                   center_y + perp_y * offset))
    else:
        # Diagonal cone: cells that are at least one step along both parts
        # of the heading (e.g. right AND down for SE), within `depth` steps,
        # and at most `half_width` cells off the center diagonal.
        for distance in range(1, depth + 1):
            for step_x in range(1, distance + 1):
                for step_y in range(1, distance + 1):
                    if max(step_x, step_y) != distance:
                        continue
                    if abs(step_x - step_y) > half_width:
                        continue
                    candidates.append((x + dx * step_x, y + dy * step_y))

    return [(cx, cy) for cx, cy in candidates
            if 0 <= cx < width and 0 <= cy < height]


def step_toward(start: int, end: int) -> int:
    return 1 if end > start else -1


def get_path_cells(drone_pos: tuple, heading: str, cell: tuple) -> list:
    """
    Return the cells between the drone and the target, not including either.

    Straight headings: go forward along the heading until level with the
    target, then sideways to it (no diagonal steps).
    Diagonal headings: step diagonally until level with the target in one
    direction, then straight to it.
    Either way the path stays inside the cone.
    """
    if heading not in DIRECTIONS:
        raise ValueError("Heading must be one of " + ", ".join(DIRECTIONS))

    x, y = drone_pos
    target_x, target_y = cell
    path = []

    if is_diagonal(heading):
        while x != target_x and y != target_y:
            x += step_toward(x, target_x)
            y += step_toward(y, target_y)
            path.append((x, y))
        while x != target_x:
            x += step_toward(x, target_x)
            path.append((x, y))
        while y != target_y:
            y += step_toward(y, target_y)
            path.append((x, y))
    elif heading in ("N", "S"):
        # Forward = along y, then sideways = along x.
        while y != target_y:
            y += step_toward(y, target_y)
            path.append((x, y))
        while x != target_x:
            x += step_toward(x, target_x)
            path.append((x, y))
    else:
        # Forward = along x, then sideways = along y.
        while x != target_x:
            x += step_toward(x, target_x)
            path.append((x, y))
        while y != target_y:
            y += step_toward(y, target_y)
            path.append((x, y))

    # Drop the target cell itself.
    if path and path[-1] == cell:
        path.pop()

    return path


def terrain_prior(tile: int) -> float:
    """How likely a person is to be on this tile. Big mountains count as mountains."""
    if tile in MOUNTAIN_TILES:
        return TERRAIN_PRIORS[MOUNTAIN]
    return TERRAIN_PRIORS.get(tile, TERRAIN_PRIORS[EMPTY])


def starting_probabilities(grid) -> list:
    """
    Make the starting probability map from the terrain priors.

    Returns rows indexed [y][x] like the grid.
    Likely terrain gets a bigger number and all the numbers add up to 1.
    """
    width, height = get_grid_size(grid)
    weights = [[terrain_prior(get_cell(grid, (x, y))) for x in range(width)]
               for y in range(height)]
    total = sum(sum(row) for row in weights)
    if total == 0:
        return weights
    return [[w / total for w in row] for row in weights]

def tree_factor(drone_type: str = DEFAULT_DRONE_TYPE) -> float:
    """How much visibility one tree keeps for this drone type (0 to 1)."""
    return min(1.0, TREE_FACTOR * DRONE_TREE_MULTIPLIERS[drone_type])


def vegetation_factor(tile, drone_type: str = DEFAULT_DRONE_TYPE) -> float:
    """
    How much visibility one tile of this vegetation keeps (0 to 1); 1 for anything else.
    Deciduous forest (TREE) keeps exactly tree_factor(); the other kinds are scaled from it,
    so a thermal camera sees through all of them better.
    """
    veg = VEGETATION.get(tile)
    if veg is None or tile == EMPTY:
        return 1.0
    relative = veg["see_through"] / VEGETATION[TREE]["see_through"]
    return min(1.0, tree_factor(drone_type) * relative)


def cover_factor(tile, drone_type: str = DEFAULT_DRONE_TYPE) -> float:
    """How visible a person standing on this tile is from above (1: in the open)."""
    veg = VEGETATION.get(tile)
    if veg is None:
        return 1.0
    return min(1.0, veg["cover"] * DRONE_TREE_MULTIPLIERS[drone_type])
  
def get_visibility(grid, drone_pos: tuple, cell: tuple, heading: str, drone_type: str = DEFAULT_DRONE_TYPE,
                   clarity: float = 1.0) -> int:
    """
    Return visibility from 0 to 100 for a target cell.

    Each tree on the path lowers visibility by tree_factor(drone_type); brush and dense
    conifers by their own vegetation_factor (brush hides less, conifers hide more).
    A mountain peak (BLOCKING_TILES) on the path blocks visibility completely; the drone
    flies above ordinary mountain tiles, so they don't block its view.
    Terrain in the target cell itself does not count.
    clarity: share of visibility the weather leaves (see WEATHER_EFFECTS).
    """
    visibility = 100
    factor = tree_factor(drone_type)
  
    for pos in get_path_cells(drone_pos, heading, cell):
        tile = get_cell(grid, pos)

        if tile in BLOCKING_TILES:
            return 0

        if tile == TREE:
            visibility *= factor
        elif tile in VEGETATION_TILES:
            visibility *= vegetation_factor(tile, drone_type)

    return int(round(visibility * clarity, 6))


# Under the canopy the drone looks sideways between the trunks instead of down through the crowns.
UNDER_CANOPY_VIEW_DEPTH = 3     # tiles it can see ahead between the trunks
TRUNK_FACTOR = 0.8              # visibility kept past each tile of trunks
UNDER_CANOPY_COVER = 0.9        # how visible a person under the trees is from below the branches


def get_visibility_under_canopy(grid, drone_pos: tuple, cell: tuple, heading: str, clarity: float = 1.0) -> int:
    """
    Visibility 0-100 of cell for a drone flying low under the trees: the crowns no longer hide
    the ground, but every tile of trunks between it and cell blocks a little (brush and peaks as usual).
    """
    visibility = 100.0
    for pos in get_path_cells(drone_pos, heading, cell):
        tile = get_cell(grid, pos)
        if tile in BLOCKING_TILES:
            return 0
        if tile in FOREST_TILES:
            visibility *= TRUNK_FACTOR
        elif tile in VEGETATION_TILES:
            visibility *= vegetation_factor(tile)
    return int(round(visibility * clarity, 6))


def cover_under_canopy(tile, drone_type: str = DEFAULT_DRONE_TYPE) -> float:
    """How visible a person on this tile is to a drone flying low (crowns no longer in the way)."""
    if tile in FOREST_TILES:
        return min(1.0, UNDER_CANOPY_COVER * DRONE_TREE_MULTIPLIERS[drone_type])
    return cover_factor(tile, drone_type)


def scan_under_canopy(grid, objects: dict, drone_pos: tuple, heading: str, clarity: float = 1.0) -> list:
    """Like scan(), for a drone flying low under the trees (shorter view, trunks instead of crowns)."""
    detections = []
    if drone_pos in objects:
        detections.append((drone_pos, classify(objects[drone_pos], 100), 100))
    for cell in get_fov_cells(drone_pos, heading, get_grid_size(grid), UNDER_CANOPY_VIEW_DEPTH):
        if cell not in objects:
            continue
        visibility = get_visibility_under_canopy(grid, drone_pos, cell, heading, clarity)
        reported = classify(objects[cell], visibility)
        if reported is not None:
            detections.append((cell, reported, visibility))
    return detections


def classify(obj_type: str, visibility: int):
    """Return the true type, 'UNKNOWN', or None."""
    if visibility >= IDENTIFY_THRESHOLD:
        return obj_type
    elif visibility >= DETECT_THRESHOLD:
        return "UNKNOWN"
    else:
        return None

def scan(grid, objects: dict, drone_pos: tuple, heading: str, depth: int = 5, half_width: int = 2,
         drone_type: str = DEFAULT_DRONE_TYPE, clarity: float = 1.0) -> list:
    """
    Scan cells in the drone's FOV.

    Args:
        grid: Rows of tile codes or Tile objects, indexed grid[y][x].
        objects: Dict mapping (x, y) to object type, e.g. {(3, 4): "PERSON"}.
        drone_pos: (x, y) of the drone.
        heading: One of the 8 headings in DIRECTIONS.

    Returns:
        List of (position, reported_type, visibility).
        Objects below the detection threshold are left out.

    The drone also looks straight down at its own tile. An object directly
    below it is always identified, the same as hovering over it in inspect().
    """
    fov_cells = get_fov_cells(drone_pos, heading, get_grid_size(grid),
                              depth, half_width)

    detections = []

    if drone_pos in objects:
        detections.append((drone_pos, classify(objects[drone_pos], 100), 100))

    for cell in fov_cells:
        if cell not in objects:
            continue

        visibility = get_visibility(grid, drone_pos, cell, heading, drone_type, clarity)
        reported_type = classify(objects[cell], visibility)

        if reported_type is not None:
            detections.append((cell, reported_type, visibility))

    return detections


def inspect(grid, objects: dict, drone_pos: tuple, target: tuple, drone_type: str = DEFAULT_DRONE_TYPE,
            clarity: float = 1.0):
    """
    Take a close look at one target cell, ignoring the cone.

    Used after the drone flies to a POI. If the drone is hovering over
    the target, it is always identified. Otherwise the drone faces the
    target and the normal visibility rules apply.

    Returns the true type, 'UNKNOWN', or None (nothing there / not visible).
    """
    if target not in objects:
        return None

    if drone_pos == target:
        return classify(objects[target], 100)

    heading = heading_toward(drone_pos, target)
    visibility = get_visibility(grid, drone_pos, target, heading, drone_type, clarity)
    return classify(objects[target], visibility)


def get_pois(detections: list) -> list:
    """Return positions (x, y) worth investigating (seen but not identified)."""
    return [pos for pos, reported_type, visibility in detections
            if reported_type == "UNKNOWN"]


def find_person(detections: list):
    """Return the (x, y) of an identified person, or None."""
    for pos, reported_type, visibility in detections:
        if is_person(reported_type):
            return pos
    return None


def place_objects(grid, counts: dict = None, exclude=(), seed=None, probability=None,
                  spawn_map=None, people_on_mountains: bool = False) -> dict:
    """
    Randomly place objects.

    Args:
        grid: Rows of tile codes or Tile objects, indexed grid[y][x].
        counts: How many of each type, e.g. {"PERSON": 1, "ANIMAL": 3}.
            "PERSON" becomes a random kind of person (CLIMBER, HIKER, SWIMMER, TOURIST);
            a kind can also be asked for directly, e.g. {"SWIMMER": 1}.
        exclude: Positions (x, y) to keep free, e.g. the drone's start.
        seed: Optional seed so the same layout can be reproduced.
        probability: Optional probability[y][x], scaled by each kind's terrain weights.
        spawn_map: Optional function kind -> weights[y][x] for that kind of person.
            Used instead of probability when given (see probability.person_spawn_map).
        people_on_mountains: Kept so older callers still work. Nothing (person, animal
            or rock) is ever placed on a mountain peak (BLOCKING_TILES).

    Returns:
        Dict mapping (x, y) to object type.
    """
    if counts is None:
        counts = DEFAULT_OBJECT_COUNTS

    rng = random.Random(seed)
    width, height = get_grid_size(grid)
    exclude = set(exclude)

    open_cells = [(x, y) for y in range(height) for x in range(width)
                  if (x, y) not in exclude]
    free_cells = [c for c in open_cells if get_cell(grid, c) not in BLOCKING_TILES]
    person_cells = free_cells
    total = sum(counts.values())
    people = sum(c for t, c in counts.items() if is_person(t))
    if total - people > len(free_cells) or total > len(person_cells):
        raise ValueError("Not enough free tiles to place all objects")

    objects = {}
    others = []
    for obj_type, count in counts.items():
        for _ in range(count):
            if not is_person(obj_type):
                others.append(obj_type)
                continue
            kind = rng.choice(sorted(PERSON_TYPE_WEIGHTS)) if obj_type == "PERSON" else obj_type
            cells = [c for c in person_cells if c not in objects]
            if spawn_map is not None:
                weights_map = spawn_map(kind)
                weights = [weights_map[y][x] for x, y in cells]
            else:
                weights = [person_weight(grid, c, kind)
                           * (probability[c[1]][c[0]] if probability is not None else 1.0)
                           for c in cells]
            if sum(weights) <= 0:
                weights = None   # nowhere likely: fall back to any allowed tile
            objects[rng.choices(cells, weights=weights, k=1)[0]] = kind

    free_cells = [c for c in free_cells if c not in objects]
    if len(others) > len(free_cells):
        raise ValueError("Not enough free tiles to place all objects")
    for obj_type in others:
        cells = [c for c in free_cells if c not in objects]
        weights = [object_weight(get_cell(grid, c), obj_type) for c in cells]
        if sum(weights) <= 0:
            weights = None   # nowhere it fits: any free tile
        objects[rng.choices(cells, weights=weights, k=1)[0]] = obj_type
    return objects
