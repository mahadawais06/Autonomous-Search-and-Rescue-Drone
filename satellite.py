"""
Procedural satellite-style picture of the terrain, in the spirit of Google Earth.

numpy only (no pygame), so it can be tested headless. renderer.py turns the
results into pygame surfaces once per map and reuses them every frame.

Colors follow the gameplay tiles exactly (a TREE tile is always forest,
a MOUNTAIN tile is always rock) and blend naturally into their neighbors:
forests are made of individual sunlit tree crowns, meadows are mottled with
shrubs, rock is eroded into gullies, and valleys sit in soft shadow.
"""

import math

import numpy as np

import config
from target_identifier import (WATER, SAND, TREE, MOUNTAIN, MOUNTAIN_TOP,
                               BIG_MOUNTAIN, BIG_MOUNTAIN_PART, FIELD, TRAIL, CONIFER,
                               FOREST_TILES)
from target_identifier import BRUSH as BRUSH_TILE   # BRUSH below is the shrub color
from world import WATER_LEVEL

# Sizes below are in pixels at this tile size; other tile sizes scale them,
# so a bigger window gets a more detailed map rather than a stretched one.
REFERENCE_TILE_PX = 15

# Land cover layers, in this order. Any tile code not listed counts as grass.
# A trail tile takes the cover around it (forest floor in a forest, grass in the open),
# and the path itself is drawn on top (see trail_layer).
WATER_C, SAND_C, GRASS_C, FOREST_C, ROCK_C, SNOW_C, FIELD_C = range(7)
LAYERS = 7
TILE_COVER = {WATER: WATER_C, SAND: SAND_C, TREE: FOREST_C, CONIFER: FOREST_C, MOUNTAIN: ROCK_C,
              BIG_MOUNTAIN: ROCK_C, BIG_MOUNTAIN_PART: ROCK_C, MOUNTAIN_TOP: SNOW_C,
              FIELD: FIELD_C}

# Colors (RGB, 0-1), muted like real aerial photos.
DEEP_WATER = (0.05, 0.12, 0.17)
SHALLOW_WATER = (0.15, 0.30, 0.31)
DRY_SAND = (0.74, 0.67, 0.53)
WET_SAND = (0.50, 0.46, 0.37)
DRY_GRASS = (0.40, 0.52, 0.22)        # green
LUSH_GRASS = (0.16, 0.36, 0.12)       # deep green
GRASS_TAN = (0.50, 0.52, 0.30)        # drier, yellower patches in meadows
ALPINE_GRASS = (0.40, 0.44, 0.30)
DRY_FIELD = (0.66, 0.56, 0.40)        # beige: dry, bare earth
FIELD_BROWN = (0.47, 0.34, 0.22)      # brown earth
MUD = (0.30, 0.21, 0.14)              # deep brown: wet mud
TRAIL_DIRT = (0.70, 0.58, 0.41)       # beige, packed earth worn by walkers
TRAIL_EDGE = (0.48, 0.37, 0.25)       # browner along the sides
BRIDGE = (0.42, 0.30, 0.19)           # where a trail crosses water: wooden footbridge
FOREST_FLOOR = (0.12, 0.15, 0.09)     # seen in gaps between tree crowns
# Canopy greens, darkest to lightest: old conifer stands, mixed woods, young leafy trees
# (alder and maple along creeks, regrowth in clearings). Each crown gets its own shade.
DARK_CANOPY = (0.04, 0.10, 0.05)
MID_CANOPY = (0.09, 0.19, 0.07)
LIGHT_CANOPY = (0.24, 0.38, 0.12)
CONIFER_HUE = (0.03, 0.10, 0.08)      # dense conifers: very dark, slightly blue-green
BRUSH = (0.17, 0.30, 0.09)            # shrubs and small trees in the open: between forest and grass
LIGHT_BRUSH = (0.27, 0.43, 0.13)
LOW_ROCK = (0.42, 0.39, 0.35)
HIGH_ROCK = (0.58, 0.56, 0.53)
SNOW = (0.86, 0.88, 0.91)
TAN_ROCK = (0.60, 0.55, 0.46)         # warmer, browner rock mixed in with the grey
SNOW_SHADOW = (-0.09, -0.03, 0.05)    # snow in shadow turns blue (added to red, green, blue)
HAZE = (0.70, 0.75, 0.80)
CONTOUR_COLOR = (250, 250, 240)       # 0-255: drawn by the renderer as its own layer

# Borders between land cover
EDGE_SHARPNESS = 2.5    # above 1 narrows the blend between neighbors (still smooth)
EDGE_WARP = 0.4         # tiles: noise bends borders so they look natural, not blocky

# Trees: one possible crown per CROWN_SPACING x CROWN_SPACING pixel cell
CROWN_SPACING = 3.2     # pixels between neighboring tree crowns
CROWN_SIZE = (0.55, 0.95)   # crown radius range, as a share of CROWN_SPACING
CROWN_RELIEF = 1.4      # how strongly each crown is lit on one side and shaded on the other
FOREST_DENSITY = 0.92   # chance of a crown in each cell deep inside a forest
MIN_CROWN_SPACING = 1.0 # pixels: smaller crowns, tufts or stones than this aren't drawn (too small to see)
TALL_CROWNS = 0.6       # the tallest trees' crowns are this much wider than the shortest (0: all alike)
MEADOW_TREES = 0.05     # chance of a lone tree in each cell on the wettest meadows
TREE_SHADOW = 0.55      # ground brightness in a tree's shadow
CROWN_TINT = 0.5        # how much each crown's shade differs from its neighbors'
STAND_TINT = 1.0        # how much whole stands (a few tiles across) differ: dark conifer vs light leafy
CREEK_TINT = 0.35       # trees by water are lighter (leafy alder, maple), like a creek seen from above
OLD_GROWTH_TINT = 0.3   # tall old trees are darker
BRUSH_DENSITY = 0.85    # chance of a shrub in each small cell inside a brush patch
BRUSH_SHARE = 0.08      # a few stray shrubs on open grass; BRUSH tiles are filled with them
CONIFER_DARKNESS = 0.55  # conifer stands are this much darker (and bluer) than leafy ones
DECIDUOUS_LIGHT = 0.18   # leafy (deciduous) stands are this much lighter
BRUSH_SIZE = 0.45       # shrubs are spaced this much closer than trees (and so are smaller)

# Ground detail
MOTTLE = 0.14           # broad light and dark patches on land
GRAIN = 0.05            # fine detail on land
RIDGE_STRENGTH = 0.25   # erosion gullies on rock: darker in the gullies
ROCK_RELIEF = 6.0       # erosion gullies on rock: lit on one side, shaded on the other
MOUNTAIN_RELIEF = 10.0  # elevation units: how far crests rise above (and gullies cut below) the smooth mountain
SCREE = 0.35            # light and dark streaks running straight down rocky slopes (scree, rockfall chutes)
SCREE_LENGTH = 9        # how long the streaks are, in steps of about a pixel
SNOW_SMOOTH = 0.7       # snow fills in small bumps: snowfields look smooth, rock ridges stay sharp
STEEP_ROCK = (14, 26)   # slope (height per tile) at which snow starts to slide off, and where it's all bare rock
MOUNTAIN_SHADE = 0.6    # extra light and shadow on mountains, for deep shaded valleys and bright faces
CREST_CELLS = (40, 20, 10, 5, 2.5)   # sizes of the ridges on mountains, in pixels at REFERENCE_TILE_PX
SNOW_LINE = 0.85        # share of the elevation range above which snow patches start on rock
PEAK_SNOW = (0.56, 0.68)    # peaks too high for the drone: bare rock low down, all snow by the top
ROCK_SHADES = (0.42, 0.30)  # rock goes from LOW_ROCK at this share of the range, to HIGH_ROCK this much higher
ALPINE = (0.38, 0.47)       # grass turns alpine between these shares of the range

# Fields and trails
FIELD_TEXTURE = 0.12    # extra rough grain on bare earth

# Ground detail: fields (bare earth and mud) and grassland
PUDDLE = (0.17, 0.18, 0.16)           # standing water in mud: dark, with a faint sky sheen
DUST = (0.76, 0.67, 0.50)             # pale, sun-dried crust on the driest ground
WEED = (0.34, 0.42, 0.18)             # tufts of grass and weeds growing in a field
WORN_DIRT = (0.55, 0.47, 0.33)        # bare, trampled spots in dry grass
PUDDLES = 0.5           # how much of the wettest mud holds puddles (0: none)
FIELD_WEEDS = 0.2       # how much of a field has grass tufts (more toward its edges)
FIELD_STONES = 0.04     # how thickly small stones are scattered over fields
GRASS_TEXTURE = 0.14    # fine light and dark clumps across grass
TUSSOCKS = 0.25         # how thickly small darker tussocks dot the grass
WORN_SPOTS = 0.35       # how strongly the driest grass wears through to dirt
TRAIL_WIDTH = 0.16      # share of a tile (never under 1.5 pixels)
TRAIL_CLEARING = 2.2    # trees are cleared this many path widths around a trail
TRAIL_ZIGZAG = 0.45     # tiles: how far a trail swings side to side where it zigzags
TRAIL_SWITCHBACK = 0.03 # height change (share of the range) per tile at which a trail zigzags fully (switchbacks)

# Sharpness
SHARPEN = 0.3           # unsharp mask: how much fine edges (crowns, paths, ridges) are crisped up
CROWN_EDGE = 0.18        # crown height over which a crown's edge fades in (smaller: crisper outlines)
LEAF_TEXTURE = 0.15     # clumps of leaves across each crown

# Light and shade
HEIGHT_BLUR = 0.6       # tiles: smooths the tile heights so slopes and contours are round
LIGHT_ALTITUDE = 40     # degrees above the horizon; the sun is in the north-west (top-left)
HEIGHT_EXAGGERATION = 1.5
HILLSHADE_STRENGTH = 0.55
DARKEST_SHADE = 0.6     # shadowed slopes keep at least this much of their color
OCCLUSION = 0.15        # valleys darker and ridges lighter, by this much at most
OCCLUSION_SPREAD = 2    # tiles: how wide an area counts as a valley's surroundings
DESATURATE = 0.12       # pull colors this far toward grey, like a real photo
HAZE_AMOUNT = 0.05      # thin atmospheric haze

# Contour lines (in elevation units, same as config.MIN/MAX_ELEVATION)
CONTOUR_INTERVAL = 10
INDEX_EVERY = 5         # every 5th line is an index line: thicker and stronger
CONTOUR_WIDTH = 1.0     # pixels
INDEX_WIDTH = 1.6
CONTOUR_ALPHA = 0.30
INDEX_ALPHA = 0.55
FLAT_SLOPE = 0.02       # height change per pixel below which ground counts as flat (no line)


def pixel_coords(tiles: int, tile_px: int) -> np.ndarray:
    """Tile coordinate of each pixel's center (0.0 = center of the first tile)."""
    return (np.arange(tiles * tile_px) + 0.5) / tile_px - 0.5


def interpolation_matrix(coords: np.ndarray, size: int, smooth: bool = False) -> np.ndarray:
    """
    Matrix that linearly interpolates a length-`size` axis at fractional positions
    `coords`: (matrix @ values)[i] is values sampled at coords[i].
    smooth=True eases between samples, which hides the grid in noise.
    """
    coords = np.clip(coords, 0, size - 1)
    i0 = np.floor(coords).astype(int)
    i1 = np.minimum(i0 + 1, size - 1)
    f = coords - i0
    if smooth:
        f = f * f * (3 - 2 * f)
    matrix = np.zeros((len(coords), size), dtype=np.float32)   # 32-bit is plenty for 8-bit color
    rows = np.arange(len(coords))
    np.add.at(matrix, (rows, i0), 1 - f)
    np.add.at(matrix, (rows, i1), f)
    return matrix


def upsample(grid: np.ndarray, row_coords: np.ndarray, col_coords: np.ndarray,
             smooth: bool = False) -> np.ndarray:
    """
    Bilinear sample of grid[..., row, col] at every (row_coords[i], col_coords[j]).
    Done as two small matrix products, which is much faster than per-pixel lookups.
    """
    rows = interpolation_matrix(row_coords, grid.shape[-2], smooth)
    cols = interpolation_matrix(col_coords, grid.shape[-1], smooth)
    # On macOS, numpy built against Apple's Accelerate sets floating-point flags during float32
    # matrix products even when the result is exact, which floods the console with
    # "divide by zero / overflow encountered in matmul" warnings. The inputs here are finite
    # interpolation weights, so silence those warnings for this product only.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        return rows @ grid @ cols.T


def value_noise(shape: tuple, cell: float, rng) -> np.ndarray:
    """Smooth random noise in [-1, 1] with features about `cell` pixels wide."""
    rows, cols = shape
    grid = rng.uniform(-1, 1, (int(rows / cell) + 2, int(cols / cell) + 2)).astype(np.float32)
    return upsample(grid, np.arange(rows) / cell, np.arange(cols) / cell, smooth=True)


def fractal_noise(shape: tuple, cells: tuple, rng) -> np.ndarray:
    """Several layers of value noise, each half the size and strength of the last."""
    total = np.zeros(shape, dtype=np.float32)
    weight = 0.0
    for i, cell in enumerate(cells):
        amplitude = 0.5 ** i
        total += amplitude * value_noise(shape, cell, rng)
        weight += amplitude
    return total / weight

def wide_blur(a: np.ndarray, radius: int) -> np.ndarray:
    """
    Same look as box_blur for a wide blur, but much quicker: blur a smaller copy, then
    enlarge it smoothly. Small blurs fall back to box_blur.
    """
    step = radius // 4
    if step < 2:
        return box_blur(a, radius)
    rows, cols = a.shape
    small = box_blur(a[step // 2::step, step // 2::step], max(1, round(radius / step)))
    row_coords = (np.arange(rows) + 0.5) / step - 0.5
    col_coords = (np.arange(cols) + 0.5) / step - 0.5
    return upsample(small, row_coords, col_coords).astype(np.float32)

def box_blur(a: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Blur a 2D array with a (2*radius+1)-wide box, `passes` times (close to a Gaussian)."""
    if radius < 1:
        return a
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(radius, radius) if ax == axis else (0, 0) for ax in range(2)]
            padded = np.pad(a, pad, mode="edge")
            sums = np.cumsum(padded, axis=axis)
            sums = np.insert(sums, 0, 0, axis=axis)
            n = a.shape[axis]
            width = 2 * radius + 1
            a = (np.take(sums, np.arange(width, width + n), axis=axis)
                 - np.take(sums, np.arange(n), axis=axis)) / width
    return a


def mix(a, b, t: np.ndarray) -> np.ndarray:
    """Per-pixel blend from color a (t=0) to color b (t=1). Returns [rows, cols, 3]."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return a + (b - a) * np.clip(t, 0, 1)[..., None]


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def tile_cover(codes: np.ndarray) -> np.ndarray:
    """Land cover layer of each tile. A trail through a forest stays forest (the path is drawn on top)."""
    codes = np.asarray(codes)
    cover = np.vectorize(lambda c: TILE_COVER.get(int(c), GRASS_C))(codes) if codes.size else codes.copy()
    trail = codes == TRAIL
    if trail.any():
        padded = np.pad(np.isin(codes, list(FOREST_TILES)), 1)
        rows, cols = codes.shape
        trees_around = sum(padded[1 + dy:1 + dy + rows, 1 + dx:1 + dx + cols]
                           for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        cover = np.where(trail & (trees_around >= 3), FOREST_C, cover)
    return cover


def trail_points(path, nudge, swing, rows: int, cols: int) -> np.ndarray:
    """
    Where a trail passes through each of its tiles, in tile units. Each point is pushed sideways,
    alternately left and right, by swing (0 to 1) of that tile: a zigzag where swing is high,
    a straight run where it is near 0. The side depends only on the tile (not on which trail or
    which way it is walked), so trails that share tiles share one path.
    """
    points = []
    for i, (x, y) in enumerate(path):
        before, after = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        dx, dy = after[0] - before[0], after[1] - before[1]
        if (dx, dy) < (0, 0):                      # the same sideways direction both ways along a trail
            dx, dy = -dx, -dy
        length = math.hypot(dx, dy) or 1.0
        side = (-dy / length, dx / length)
        ty, tx = min(y, rows - 1), min(x, cols - 1)
        step = x if abs(dx) >= abs(dy) else y      # counts up one tile per step, either way along the trail
        sign = 1 if step % 2 else -1
        push = sign * TRAIL_ZIGZAG * swing[ty, tx]
        points.append((x + 0.5 + side[0] * push + nudge[ty, tx, 0],
                       y + 0.5 + side[1] * push + nudge[ty, tx, 1]))
    if len(points) > 1:
        points[0] = (path[0][0] + 0.5, path[0][1] + 0.5)
        points[-1] = (path[-1][0] + 0.5, path[-1][1] + 0.5)
    return np.array(points, dtype=np.float64)


def trail_layer(trails, shape: tuple, tile_w: float, tile_h: float, rng, elevation=None) -> tuple:
    """
    Hiking trails as narrow dirt paths that zigzag up slopes (switchbacks) and here and there on
    the flat, with straight runs in between. trails: lists of (x, y) tiles in walking order.
    elevation: optional tile heights; steeper ground makes a trail zigzag more.
    Returns (path coverage 0-1, how far across the path each pixel is: 0 middle, 1 edge).
    """
    across = np.full(shape, 9.0, dtype=np.float32)
    half = max(0.75, TRAIL_WIDTH * tile_w / 2)
    rows, cols = max(1, round(shape[0] / tile_h)), max(1, round(shape[1] / tile_w))
    nudge = rng.uniform(-0.1, 0.1, (rows, cols, 2))
    # How much each tile's trail swings side to side: patches of wiggle, plus switchbacks on slopes.
    wiggle = smoothstep(-0.2, 0.5, value_noise((rows, cols), 4.0, rng))
    swing = wiggle * 0.7
    if elevation is not None and rows > 1 and cols > 1:
        e = np.asarray(elevation, dtype=np.float32)[:rows, :cols]
        span = max(float(config.MAX_ELEVATION - config.MIN_ELEVATION), 1.0)
        gy, gx = np.gradient(e / span)
        swing = np.maximum(swing, smoothstep(0.0, TRAIL_SWITCHBACK, np.hypot(gx, gy)))
    for path in trails or []:
        if len(path) < 2:
            continue
        points = trail_points(path, nudge, swing, rows, cols) * (tile_w, tile_h)
        for _ in range(1):                         # take the very tips off the corners (Chaikin's method)
            q = 0.75 * points[:-1] + 0.25 * points[1:]
            r = 0.25 * points[:-1] + 0.75 * points[1:]
            points = np.vstack([points[:1], np.column_stack([q, r]).reshape(-1, 2), points[-1:]])
        for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
            pad = half + 2
            c0, c1 = int(max(0, min(ax, bx) - pad)), int(min(shape[1], max(ax, bx) + pad + 1))
            r0, r1 = int(max(0, min(ay, by) - pad)), int(min(shape[0], max(ay, by) + pad + 1))
            if c0 >= c1 or r0 >= r1:
                continue
            py = np.arange(r0, r1)[:, None] + 0.5
            px = np.arange(c0, c1)[None, :] + 0.5
            dx, dy = bx - ax, by - ay
            t = np.clip(((px - ax) * dx + (py - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
            dist = np.hypot(px - (ax + t * dx), py - (ay + t * dy))
            np.minimum(across[r0:r1, c0:c1], dist / half, out=across[r0:r1, c0:c1])
    coverage = np.clip((1 - across) * half + 0.5, 0, 1)   # 1 inside, a one-pixel soft edge
    return coverage, np.clip(across, 0, 1)


def cover_weights(codes: np.ndarray, row_coords: np.ndarray, col_coords: np.ndarray,
                  tile_px: float, rng) -> np.ndarray:
    """
    How much each land cover shows at each pixel, as [LAYERS, rows, cols] summing to 1.
    Each tile is 100% its own cover at its center and blends into its neighbors
    toward its edges, along borders bent by noise.
    """
    cover = tile_cover(codes)
    weights = np.stack([upsample((cover == layer).astype(np.float32), row_coords, col_coords)
                        for layer in range(LAYERS)])

    # Bend the borders: each pixel takes its weights from a nearby, noise-shifted pixel.
    shape = weights.shape[1:]
    cells = (tile_px * 1.5, tile_px * 0.75, tile_px * 0.4)
    shift = EDGE_WARP * tile_px
    from_row = np.arange(shape[0])[:, None] + shift * fractal_noise(shape, cells, rng)
    from_col = np.arange(shape[1])[None, :] + shift * fractal_noise(shape, cells, rng)
    from_row = np.clip(np.rint(from_row), 0, shape[0] - 1).astype(int)
    from_col = np.clip(np.rint(from_col), 0, shape[1] - 1).astype(int)
    weights = weights[:, from_row, from_col] ** EDGE_SHARPNESS
    return weights / np.maximum(weights.sum(axis=0), 1e-9)


def terrain_height(elevation, tile_w: int, tile_h: int) -> np.ndarray:
    """Tile heights smoothed into a per-pixel height field (same units as elevation)."""
    elevation = np.asarray(elevation, dtype=np.float32)
    rows, cols = elevation.shape
    height = upsample(elevation, pixel_coords(rows, tile_h), pixel_coords(cols, tile_w))
    return wide_blur(height, int(HEIGHT_BLUR * tile_w))


def lit_from_north_west(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """
    How much a surface with these slopes faces the sun, relative to flat ground
    (1 = flat, more = facing the north-west sun, less = facing away).
    """
    alt = np.radians(LIGHT_ALTITUDE)
    sun = np.array([-np.cos(alt) / np.sqrt(2), -np.cos(alt) / np.sqrt(2), np.sin(alt)])
    facing = (-dx * sun[0] - dy * sun[1] + sun[2]) / np.sqrt(dx * dx + dy * dy + 1)
    return facing / sun[2]


def hillshade(height: np.ndarray, px_scale: float = 1.0) -> np.ndarray:
    """
    Brightness multiplier per pixel: 1 on flat ground, brighter on slopes facing
    the north-west sun, darker on slopes facing away. px_scale is the tile size
    relative to REFERENCE_TILE_PX, so slopes look the same at any size.
    """
    dy, dx = np.gradient(height * HEIGHT_EXAGGERATION * px_scale)
    return np.clip(1 + HILLSHADE_STRENGTH * (lit_from_north_west(dx, dy) - 1), DARKEST_SHADE, 1.4)


def occlusion(height: np.ndarray, spread_px: int) -> np.ndarray:
    """Brightness multiplier: below 1 in hollows and valleys, above 1 on ridges."""
    span = config.MAX_ELEVATION - config.MIN_ELEVATION
    relative = (height - wide_blur(height, spread_px)) / (span * 0.1)
    return 1 + OCCLUSION * np.tanh(relative)


def contour_alpha(height: np.ndarray, px_scale: float = 1.0) -> np.ndarray:
    """
    Opacity of contour lines at each pixel. Lines follow every CONTOUR_INTERVAL of
    height and keep an even pixel width on gentle and steep slopes alike.
    Flat ground gets no line, even if it sits exactly on a contour level.
    """
    dy, dx = np.gradient(height)
    slope = np.hypot(dx, dy)                              # height change per pixel
    fade_on_flat = np.clip(slope * px_scale / FLAT_SLOPE, 0, 1)
    slope = np.maximum(slope, 1e-6)
    level = np.round(height / CONTOUR_INTERVAL)
    pixels_away = np.abs(height - level * CONTOUR_INTERVAL) / slope
    index = (level % INDEX_EVERY) == 0
    width = np.where(index, INDEX_WIDTH, CONTOUR_WIDTH)
    alpha = np.where(index, INDEX_ALPHA, CONTOUR_ALPHA)
    return np.clip(width / 2 + 0.5 - pixels_away, 0, 1) * alpha * fade_on_flat


def contour_layer(codes, elevation, tile_w: int, tile_h: int) -> np.ndarray:
    """Contour line opacity (uint8, 0-255) for every pixel of the map, none over water."""
    codes = np.asarray(codes)
    water = upsample((codes == WATER).astype(np.float32),
                     pixel_coords(codes.shape[0], tile_h), pixel_coords(codes.shape[1], tile_w))
    height = terrain_height(elevation, tile_w, tile_h)
    alpha = contour_alpha(height, tile_w / REFERENCE_TILE_PX) * (1 - np.clip(water * 2, 0, 1))
    return (alpha * 255).astype(np.uint8)

def scree_streaks(height: np.ndarray, rng, steps: int = SCREE_LENGTH) -> np.ndarray:
    """
    Thin streaks (about -1 to 1) that run straight down every slope, like scree, talus and
    rockfall chutes on a mountainside seen from above. Random grain is smeared along the
    downhill direction (line integral convolution), at half resolution to keep it quick.
    """
    small = height[::2, ::2]
    rows, cols = small.shape
    if rows < 2 or cols < 2:
        return np.zeros_like(height)
    gy, gx = np.gradient(small)
    length = np.hypot(gx, gy) + 1e-6
    ux, uy = gx / length, gy / length
    grain = rng.random(small.shape).astype(np.float32)
    total = grain.copy()
    ys, xs = np.mgrid[0:rows, 0:cols].astype(np.float32)
    for sign in (1, -1):                       # follow the slope both uphill and downhill
        px, py = xs.copy(), ys.copy()
        for _ in range(steps):
            ix = np.clip(np.rint(px).astype(int), 0, cols - 1)
            iy = np.clip(np.rint(py).astype(int), 0, rows - 1)
            px += sign * ux[iy, ix]
            py += sign * uy[iy, ix]
            total += grain[np.clip(np.rint(py).astype(int), 0, rows - 1),
                           np.clip(np.rint(px).astype(int), 0, cols - 1)]
    total = (total - total.mean()) / (total.std() + 1e-6)
    big = np.repeat(np.repeat(total, 2, axis=0), 2, axis=1)[:height.shape[0], :height.shape[1]]
    return np.clip(big / 1.8, -1, 1)


def crests(shape: tuple, px_scale: float, rng) -> np.ndarray:
    """
    Mountain relief (about 0 to 1): branching knife-edge ridges with V-shaped gullies between
    them, from a few tiles across down to a few pixels. Each finer layer is strongest along
    the ridges of the layer before it, the way spurs branch off a main ridge.
    """
    total = np.zeros(shape, dtype=np.float32)
    weight, amplitude, along_ridge = 0.0, 1.0, np.ones(shape, dtype=np.float32)
    for cell in CREST_CELLS:
        ridge = 1 - np.abs(value_noise(shape, cell * px_scale, rng))   # a sharp crest where the noise crosses 0
        total += amplitude * ridge * along_ridge
        weight += amplitude
        along_ridge = np.clip(ridge * 1.6, 0, 1)
        amplitude *= 0.6
    return total / weight


def crown_heights(density: np.ndarray, rng, px_scale: float = 1.0, size=None, tints: bool = False):
    """
    Round tree crowns as a height field (0 = ground, up to 1 at a crown's top).
    The map is split into small cells; each cell may hold one crown at a random
    spot with a random size, with a chance set by `density` (0-1) there.
    size: optional per-pixel 0-1 tree height; taller trees get wider crowns.
    tints: also return each pixel's crown tint (a random 0-1 number per crown), as (height, tint).
    """
    rows, cols = density.shape
    s = CROWN_SPACING * px_scale
    if s < MIN_CROWN_SPACING or not density.any():   # too small to see at this size, or nothing to draw
        empty = np.zeros((rows, cols), dtype=np.float32)
        return (empty, empty.copy()) if tints else empty
    cell_rows, cell_cols = int(rows / s) + 2, int(cols / s) + 2
    spot_y = (np.arange(cell_rows)[:, None] + rng.random((cell_rows, cell_cols))) * s
    spot_x = (np.arange(cell_cols)[None, :] + rng.random((cell_rows, cell_cols))) * s
    radius = rng.uniform(*CROWN_SIZE, (cell_rows, cell_cols)) * s
    spot = (np.clip(spot_y.astype(int), 0, rows - 1), np.clip(spot_x.astype(int), 0, cols - 1))
    at_spot = density[spot]
    if size is not None:
        radius = radius * (1 + TALL_CROWNS * (size[spot] - 0.5))
    present = rng.random((cell_rows, cell_cols)) < at_spot
    # Per cell: spot y, spot x, and 1 / radius^2 (huge where there is no crown, so it adds nothing).
    crowns = np.stack([spot_y, spot_x, np.where(present, 1 / radius ** 2, 1e9),
                       rng.random((cell_rows, cell_cols))]).astype(np.float32)

    height = np.zeros((rows, cols), dtype=np.float32)
    tint = np.zeros((rows, cols), dtype=np.float32)
    # Work band by band, and only over the stretch of each band where something grows
    # (crowns reach up to 2 cells, so a margin of that much is kept around it).
    band, reach = max(32, int(8 * s)), int(2 * s) + 2
    for r0 in range(0, rows, band):
        r1 = min(rows, r0 + band)
        near = density[max(0, r0 - reach):min(rows, r1 + reach)]
        filled = np.flatnonzero(near.any(axis=0))
        if not len(filled):
            continue
        c0, c1 = max(0, filled[0] - reach), min(cols, filled[-1] + reach + 1)
        py = np.arange(r0, r1, dtype=np.float32)[:, None] + 0.5
        px = np.arange(c0, c1, dtype=np.float32)[None, :] + 0.5
        cy = (py[:, 0] // s).astype(int)
        cx = (px[0] // s).astype(int)
        h = height[r0:r1, c0:c1]
        tn = tint[r0:r1, c0:c1]
        for dy in (-1, 0, 1):                   # a crown can reach into neighboring cells
            by_row = np.take(crowns, np.clip(cy + dy, 0, cell_rows - 1), axis=1)
            for dx in (-1, 0, 1):
                sy, sx, inv_r2, shade = np.take(by_row, np.clip(cx + dx, 0, cell_cols - 1), axis=2)
                dome = 1 - ((py - sy) ** 2 + (px - sx) ** 2) * inv_r2
                if tints:
                    np.copyto(tn, shade, where=dome > h)   # the crown on top gives its tint
                np.maximum(h, dome, out=h)
    height = np.sqrt(height)
    return (height, tint) if tints else height


def canopy_color(lightness: np.ndarray) -> np.ndarray:
    """Canopy green for a lightness of 0 (dark old conifers) through 0.5 (mixed) to 1 (light, leafy)."""
    low = mix(DARK_CANOPY, MID_CANOPY, lightness * 2)
    high = mix(MID_CANOPY, LIGHT_CANOPY, lightness * 2 - 1)
    return np.where((lightness < 0.5)[..., None], low, high)


def trees(forest: np.ndarray, meadow: np.ndarray, moisture: np.ndarray,
          patches: np.ndarray, rng, px_scale: float = 1.0, stature=None, clearing=None,
          stands=None, near_water=None, brush=None, conifer=None) -> tuple:
    """
    Individual tree crowns, and shrubs out in the open. Returns (coverage 0-1 per pixel,
    colors, shadow 0-1 per pixel). Crowns are dense inside forests, thin out at their edges,
    and stand alone here and there on wet meadows. Each crown has its own shade of green, and
    whole stands are darker (old conifers) or lighter (young leafy trees, alders along creeks).
    brush: optional 0-1 per pixel, where patches of shrubs and small trees grow in the open.
    Each crown is lit on its north-west side, shaded on the other, and casts a short shadow
    to the south-east.
    """
    density = FOREST_DENSITY * smoothstep(0.05, 0.6, forest) + MEADOW_TREES * meadow * moisture
    if clearing is not None:
        density = density * (1 - clearing)          # no trees on a trail
    size = stature
    if conifer is not None and conifer.any():
        # Conifers: narrow, pointed crowns packed closely (a closed canopy), so they read as
        # finer, darker texture than the broad round crowns of leafy trees.
        base = stature if stature is not None else np.full(density.shape, 0.5, dtype=np.float32)
        size = base * (1 - 0.75 * conifer)
        density = np.minimum(1.0, density * (1 + 0.15 * conifer))
    height, tint = crown_heights(density, rng, px_scale, size, tints=True)
    coverage = smoothstep(0.0, CROWN_EDGE, height)

    dy, dx = np.gradient(height * CROWN_RELIEF * px_scale)
    shade = np.clip(lit_from_north_west(dx, dy), 0.55, 1.35)
    leaves = value_noise(height.shape, max(1.2, 0.9 * px_scale), rng)     # clumps of leaves
    shade = shade * (1 + LEAF_TEXTURE * leaves * np.clip(height * 2, 0, 1))
    zero = np.zeros_like(coverage)
    lightness = (0.32 + STAND_TINT * (stands if stands is not None else zero)
                 + CREEK_TINT * (near_water if near_water is not None else zero)
                 - OLD_GROWTH_TINT * ((stature if stature is not None else 0.5 + zero) - 0.5)
                 + 0.15 * (patches - 0.2) - 0.15 * (moisture - 0.5)
                 + CROWN_TINT * (tint - 0.5))
    color = canopy_color(np.clip(lightness, 0, 1)) * shade[..., None]
    if conifer is not None and conifer.any():
        color = color + (np.asarray(CONIFER_HUE, dtype=np.float32) * shade[..., None] - color) * (0.45 * conifer)[..., None]

    if brush is not None and brush.any():
        # Shrubs: smaller, lower crowns, a lighter green, each with its own shade.
        low_density = BRUSH_DENSITY * brush * meadow
        if clearing is not None:
            low_density = low_density * (1 - clearing)
        bush, bush_tint = crown_heights(low_density, rng, px_scale * BRUSH_SIZE, tints=True)
        bush_cover = smoothstep(0.0, CROWN_EDGE * 1.2, bush) * (1 - coverage)
        bdy, bdx = np.gradient(bush * CROWN_RELIEF * 0.6 * px_scale * BRUSH_SIZE)
        bush_shade = np.clip(lit_from_north_west(bdx, bdy), 0.6, 1.3)
        bush_color = mix(BRUSH, LIGHT_BRUSH, 0.2 + 0.7 * bush_tint * (0.6 + patches))
        bush_color = bush_color * bush_shade[..., None]
        total = coverage + bush_cover
        color = (color * coverage[..., None] + bush_color * bush_cover[..., None]) / np.maximum(total, 1e-6)[..., None]
        coverage = total

    shadow = np.zeros_like(coverage)
    down, right = max(1, round(2 * px_scale)), max(1, round(px_scale))   # cast toward the south-east
    shadow[down:, right:] = coverage[:-down, :-right]
    return coverage, color, shadow


def bake(codes, elevation, moisture, tile_w: int, tile_h: int, seed: int = 0,
         tree_height=None, trails=None) -> np.ndarray:
    """
    Paint the whole map as a satellite image (without contour lines; see contour_layer).

    Args:
        codes, elevation, moisture: Rows of tile values, indexed [y][x].
        tile_w, tile_h: Size of one tile in pixels.
        seed: Seed for the texture noise, so a map always looks the same.
        tree_height: Optional rows of tree heights in metres (taller trees, wider crowns).
        trails: Optional hiking trails, each a list of (x, y) tiles, drawn as dirt paths.

    Returns:
        RGB image as a uint8 array [rows, cols, 3], tile_h * height by tile_w * width pixels.
    """
    codes = np.asarray(codes)
    rows, cols = codes.shape
    rng = np.random.default_rng(seed)
    row_coords, col_coords = pixel_coords(rows, tile_h), pixel_coords(cols, tile_w)
    shape = (len(row_coords), len(col_coords))

    low, high = config.MIN_ELEVATION, config.MAX_ELEVATION
    height = terrain_height(elevation, tile_w, tile_h)
    e = (height - low) / (high - low)
    m = upsample(np.asarray(moisture, dtype=np.float32), row_coords, col_coords)
    weights = cover_weights(codes, row_coords, col_coords, tile_w, rng)

    k = tile_w / REFERENCE_TILE_PX
    cells = lambda *sizes: tuple(size * k for size in sizes)
    patches = fractal_noise(shape, cells(64, 32, 16), rng)    # broad variation in color
    detail = fractal_noise(shape, cells(6, 3, 1.5), rng)      # fine grain
    ridges = 1 - np.abs(fractal_noise(shape, cells(16, 8, 4, 2), rng))
    hue = fractal_noise(shape, cells(12, 6), rng)             # meadow color shifts
    # Mountains get their own relief, finer than a tile: sharp crests and deep gullies, so
    # peaks stay crisp up close instead of being smooth, tile-sized bumps.
    mountain = wide_blur(smoothstep(0.15, 0.7, weights[ROCK_C] + weights[SNOW_C]), max(1, tile_w // 3))
    if mountain.any():
        height = height + MOUNTAIN_RELIEF * mountain * (crests(shape, k, rng) - 0.5)
        e = (height - low) / (high - low)
    near_water = wide_blur(weights[WATER_C], tile_w // 2)

    # Ground color of each cover.
    water = mix(DEEP_WATER, SHALLOW_WATER, np.maximum((e / WATER_LEVEL) ** 2, 1 - weights[WATER_C]) + 0.15 * patches)
    sand = mix(DRY_SAND, WET_SAND, np.maximum(m * 0.6, near_water * 1.5))
    grass = mix(DRY_GRASS, LUSH_GRASS, m + 0.25 * patches + 0.15 * hue)
    grass = grass + (np.asarray(GRASS_TAN, dtype=np.float32) - grass) * np.clip(-patches * 1.5, 0, 0.6)[..., None]
    grass = grass + (np.asarray(ALPINE_GRASS, dtype=np.float32) - grass) * smoothstep(*ALPINE, e)[..., None]
        # Ground detail: fine clumps of lighter and darker grass, and bare trampled spots where it's driest.
    clumps = fractal_noise(shape, cells(4, 2, 1), rng)
    grass = grass * (1 + GRASS_TEXTURE * clumps)[..., None]
    tussock = smoothstep(0.5 - TUSSOCKS, 0.75 - TUSSOCKS, detail)                        # small darker tussocks
    grass = grass * (1 - 0.12 * tussock)[..., None]
    worn = smoothstep(0.35, 0.0, m + 0.3 * patches) * smoothstep(0.2, 0.5, hue)
    grass = grass + (np.asarray(WORN_DIRT, dtype=np.float32) - grass) * (worn * WORN_SPOTS)[..., None]
    rock = mix(LOW_ROCK, HIGH_ROCK, (e - ROCK_SHADES[0]) / ROCK_SHADES[1]) * (1 - RIDGE_STRENGTH / 2 + RIDGE_STRENGTH * ridges)[..., None]
    # Mountain texture: bands of tan and grey rock, scree streaks running down the slopes, and
    # snow that only lies where the ground is gentle enough to hold it.
    rock = rock + (np.asarray(TAN_ROCK, dtype=np.float32) - rock) * (0.5 * smoothstep(-0.1, 0.5, patches + 0.4 * hue))[..., None]
    if mountain.any():
        streaks = scree_streaks(height, rng) * mountain
        sy, sx = np.gradient(height)
        steep = np.hypot(sx, sy) * tile_w
    else:
        streaks, steep = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
    rock = rock * (1 + SCREE * streaks)[..., None]
    holds_snow = 1 - smoothstep(*STEEP_ROCK, steep)
    snow_patches = smoothstep(0, 0.12, e - SNOW_LINE + 0.05 * detail - 0.06 * ridges) * holds_snow
    rock = rock + (np.asarray(SNOW, dtype=np.float32) - rock) * snow_patches[..., None]
    floor = np.broadcast_to(np.asarray(FOREST_FLOOR, dtype=np.float32), shape + (3,))
    # Peaks: bare high rock lower down, snowfields higher up with rock along the ridges and gullies.
    snowfield = mix(HIGH_ROCK, SNOW, smoothstep(0.15, 0.55, detail * 0.5 + 0.9 - 0.6 * (1 - ridges)))
    snow_cover = smoothstep(*PEAK_SNOW, e + 0.03 * detail - 0.04 * (1 - ridges)) * holds_snow
    snowfield = snowfield * (1 + 0.04 * streaks)[..., None]           # faint flow lines in the snow
    if mountain.any():                                                # snow smooths over small bumps
        smooth = box_blur(height, max(1, tile_w // 5))
        height = height + (smooth - height) * (weights[SNOW_C] * snow_cover * SNOW_SMOOTH)
    bare_peak = mix(HIGH_ROCK, TAN_ROCK, 0.35 * smoothstep(-0.1, 0.5, patches)) * (1 + SCREE * streaks)[..., None]
    snow = mix(bare_peak, (0, 0, 0), 0.05 * (1 - ridges)) * (1 - snow_cover[..., None]) + snowfield * snow_cover[..., None]
    # Fields: natural bare earth, beige where dry, brown, and deep brown mud where wet.
    soil = np.clip(m * 1.2 + 0.35 * patches + 0.2 * hue - 0.25, 0, 1)
    field = mix(DRY_FIELD, FIELD_BROWN, smoothstep(0.0, 0.55, soil))
    field = field + (np.asarray(MUD, dtype=np.float32) - field) * smoothstep(0.55, 1.0, soil)[..., None]
    field = field * (1 + FIELD_TEXTURE * detail)[..., None]          # clods and puddles
    field = field * (1 + FIELD_TEXTURE * detail)[..., None]          # clods
    # More detail: mottled earth, pale dust where dry, puddles in the wettest mud, stones,
    # and tufts of grass and weeds, thicker toward the edges of a field.
    field = field * (1 + 0.10 * hue)[..., None]
    field = field + (np.asarray(DUST, dtype=np.float32) - field) * (smoothstep(0.25, 0.0, soil) * smoothstep(0.1, 0.6, hue) * 0.6)[..., None]
    in_field = weights[FIELD_C] > 0.5
    wettest = np.quantile(soil[in_field], 0.75) if in_field.any() else 1.0   # puddles in the wettest quarter
    puddle = (smoothstep(wettest, wettest + 0.12, soil) * smoothstep(0.25, 0.45, fractal_noise(shape, cells(8, 4), rng))
              * smoothstep(0.35, 0.6, soil) * PUDDLES)
    sheen = mix(PUDDLE, SHALLOW_WATER, 0.25 + 0.25 * detail)
    field = field + (sheen - field) * puddle[..., None]
    edge = smoothstep(0.95, 0.4, weights[FIELD_C])                   # 1 toward a field's edge
    weedy = smoothstep(0.1, 0.5, patches) * FIELD_WEEDS + 0.4 * edge
    tuft, tuft_tint = crown_heights(np.clip(weedy, 0, 1) * weights[FIELD_C] * (1 - puddle), rng, k * 0.35, tints=True)
    tufts = smoothstep(0.0, 0.3, tuft)
    weed = mix(WEED, DRY_GRASS, 0.5 * tuft_tint) * (0.8 + 0.35 * tuft)[..., None]   # lit tops, darker sides
    field = field + (weed - field) * tufts[..., None]
    pebbles = crown_heights(np.full(shape, FIELD_STONES, dtype=np.float32), rng, k * 0.22)  # small round stones
    stones = smoothstep(0.0, 0.4, pebbles) * (1 - puddle) * (1 - tufts)
    field = field * (1 + 0.22 * stones * np.sign(detail + 0.3))[..., None]  # mostly pale stones, some dark

    image = np.zeros(shape + (3,), dtype=np.float32)
    for layer, color in enumerate((water, sand, grass, floor, rock, snow, field)):
        if weights[layer].any():   # e.g. no peaks on this map: no snow
            image += weights[layer][..., None] * color

    # Fine texture on land; water stays smooth.
    land = 1 - weights[WATER_C]
    image *= (1 + land * (MOTTLE * patches + GRAIN * detail))[..., None]

    # Eroded relief on rock and snow: each gully lit on one side, shaded on the other.
    gy, gx = np.gradient(ridges * ROCK_RELIEF * k)
    rock_light = np.clip(lit_from_north_west(gx, gy), 0.5, 1.4)
    snow_light = np.minimum(rock_light, 1.05)   # snow is already bright: shade it, don't blow it out
    image *= (1 + weights[ROCK_C] * (rock_light - 1) + weights[SNOW_C] * (snow_light - 1))[..., None]

    # Hiking trails: a narrow dirt path, a wooden footbridge where one crosses water.
    path, across = trail_layer(trails, shape, tile_w, tile_h, rng, elevation)
    if path.any():
        dirt = mix(TRAIL_DIRT, TRAIL_EDGE, smoothstep(0.35, 1.0, across) + 0.3 * detail)
        dirt = dirt + (np.asarray(BRIDGE, dtype=np.float32) - dirt) * smoothstep(0.4, 0.7, weights[WATER_C])[..., None]
        image = image * (1 - path[..., None]) + dirt * path[..., None]
        clearing = box_blur(path, max(1, int(TRAIL_CLEARING * TRAIL_WIDTH * tile_w / 2)))
        clearing = np.clip(clearing * 3, 0, 1)
    else:
        clearing = None

    # Tree crowns and their shadows (taller trees have wider crowns).
    stature = None
    if tree_height is not None:
        low_t, high_t = config.TREE_HEIGHT
        stature = upsample(np.clip((np.asarray(tree_height, dtype=np.float32) - low_t) / (high_t - low_t), 0, 1),
                           row_coords, col_coords)
    # Stands of darker and lighter trees, and patches of brush in the open (more by forests).
    stands = fractal_noise(shape, cells(48, 20, 8), rng)
    brush_noise = fractal_noise(shape, cells(40, 16), rng) + 0.2 * wide_blur(weights[FOREST_C], tile_w)
    grassy = weights[GRASS_C] > 0.5
    brush = None
    if grassy.any() and BRUSH_SHARE > 0:
        cutoff = np.quantile(brush_noise[grassy], 1 - BRUSH_SHARE)
        brush = smoothstep(cutoff - 0.08, cutoff + 0.08, brush_noise)
    # Brush tiles are thick with shrubs; conifer stands are dark, leafy stands lighter.
    brush_tiles = upsample((codes == BRUSH_TILE).astype(np.float32), row_coords, col_coords)
    if brush_tiles.any():
        brush = np.maximum(brush if brush is not None else 0, smoothstep(0.25, 0.6, brush_tiles))
    conifer = upsample((codes == CONIFER).astype(np.float32), row_coords, col_coords)
    leafy = upsample((codes == TREE).astype(np.float32), row_coords, col_coords)
    stands = stands * 0.6 - CONIFER_DARKNESS * conifer + DECIDUOUS_LIGHT * leafy
    creek = smoothstep(0.02, 0.4, wide_blur(weights[WATER_C], tile_w))
    coverage, canopy, shadow = trees(weights[FOREST_C], weights[GRASS_C], m, patches, rng, k,
                                     stature, clearing, stands, creek, brush, conifer)
    image *= (1 - (1 - TREE_SHADOW) * shadow * (1 - coverage))[..., None]
    image = image * (1 - coverage[..., None]) + canopy * coverage[..., None]

    # Sunlight and shade. Water is drawn flat, the way a lake looks from above. Rivers and
    # mountain lakes above lake level keep their own height (a river runs downhill).
    water_surface = low + WATER_LEVEL * (high - low)
    flat_water = height * land + np.maximum(water_surface, height) * weights[WATER_C]
    light = hillshade(flat_water, k) * occlusion(flat_water, OCCLUSION_SPREAD * tile_w)
    light = 1 + (light - 1) * (1 + MOUNTAIN_SHADE * mountain)          # deeper relief on mountains
    light = np.where(weights[SNOW_C] > 0, np.minimum(light, 1 + (light - 1) * 0.4), light)   # no glowing snow
    image *= light[..., None]
    snowy = weights[SNOW_C] * snow_cover + weights[ROCK_C] * snow_patches
    in_shadow = np.clip((1 - light) * 1.6, 0, 1) * snowy
    image = image + np.asarray(SNOW_SHADOW, dtype=np.float32) * in_shadow[..., None]   # blue snow in shadow

    # A little desaturation and haze, like a photo taken from high up.
    grey = image.mean(axis=2, keepdims=True)
    image = image + (grey - image) * DESATURATE
    image = image + (np.asarray(HAZE, dtype=np.float32) - image) * HAZE_AMOUNT

    # Crisp up fine edges (crowns, paths, ridges) so the picture stays sharp when zoomed in.
    if SHARPEN > 0:
        for c in range(3):
            channel = image[..., c]
            image[..., c] = channel + SHARPEN * (channel - box_blur(channel, 1, passes=1))

    return (np.clip(image, 0, 1) * 255).astype(np.uint8)
