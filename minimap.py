"""
Small, one-pixel-per-tile pictures of a simulation in each presentation style:

    terrain    land cover colors, shaded by height
    heatmap    the live probability map over a muted terrain
    obstacles  elevation colors, every tile above the drone's ceiling in red
    tactical   minimal: dark ground, obstacles, searched area

Pure numpy (they're turned into pygame surfaces by the callers), so they're quick enough to
redraw for every simulation card on the dashboard and cheap to test.
"""

import numpy as np

import config
from target_identifier import (EMPTY, TREE, MOUNTAIN, BIG_MOUNTAIN, BIG_MOUNTAIN_PART, WATER, SAND,
                               MOUNTAIN_TOP, FIELD, TRAIL, BRUSH, CONIFER)

PALETTE = {
    EMPTY: (128, 156, 82), BRUSH: (108, 134, 60), TREE: (60, 104, 46), CONIFER: (28, 62, 44),
    WATER: (52, 98, 130), SAND: (200, 184, 142), FIELD: (150, 118, 84), TRAIL: (192, 164, 114),
    MOUNTAIN: (132, 126, 118), BIG_MOUNTAIN: (132, 126, 118), BIG_MOUNTAIN_PART: (132, 126, 118),
    MOUNTAIN_TOP: (226, 229, 233),
}
BLOCKED = (196, 48, 48)
EXCLUDED = (90, 30, 30)
TACTICAL_GROUND = (38, 42, 48)
TACTICAL_VEG = (46, 54, 54)
TACTICAL_BLOCKED = (122, 46, 52)
TACTICAL_SEARCHED = (58, 78, 98)


def gradient(values: np.ndarray) -> np.ndarray:
    """0-1 values to colors: blue (low) through cyan, green and yellow to red (high), [..., 3] uint8."""
    v = np.clip(values, 0, 1)[..., None]
    stops = np.array([[40, 60, 200], [0, 190, 220], [40, 200, 80], [250, 220, 40], [230, 50, 40]], dtype=float)
    pos = v * (len(stops) - 1)
    i = np.clip(np.floor(pos).astype(int), 0, len(stops) - 2)
    f = pos - i
    color = stops[i[..., 0]] * (1 - f) + stops[i[..., 0] + 1] * f
    return color.astype(np.uint8)


def _codes(terrain) -> np.ndarray:
    return np.array(terrain.terrain).reshape(terrain.height, terrain.width)


def _shade(terrain) -> np.ndarray:
    e = np.array(terrain.elevation, dtype=float).reshape(terrain.height, terrain.width)
    low, high = config.MIN_ELEVATION, config.MAX_ELEVATION
    return 0.8 + 0.35 * np.clip((e - low) / (high - low), 0, 1)


def terrain_rgb(terrain) -> np.ndarray:
    codes = _codes(terrain)
    rgb = np.zeros(codes.shape + (3,), dtype=float)
    for code, color in PALETTE.items():
        rgb[codes == code] = color
    rgb[~np.isin(codes, list(PALETTE))] = PALETTE[EMPTY]
    rgb *= _shade(terrain)[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def heatmap_rgb(terrain, belief) -> np.ndarray:
    base = terrain_rgb(terrain).astype(float)
    grey = base.mean(axis=2, keepdims=True) * 0.55
    if belief is None:
        return grey.repeat(3, axis=2).astype(np.uint8)
    p = belief.p
    top = p.max() or 1.0
    heat = gradient(np.sqrt(p / top)).astype(float)     # square root: the tail stays visible
    alpha = np.clip(p / top * 4, 0, 0.85)[..., None]
    return (grey * (1 - alpha) + heat * alpha).astype(np.uint8)


def obstacle_rgb(terrain) -> np.ndarray:
    e = np.array(terrain.elevation, dtype=float).reshape(terrain.height, terrain.width)
    low, high = config.MIN_ELEVATION, config.MAX_ELEVATION
    rgb = gradient(np.clip((e - low) / (high - low), 0, 1)).astype(float) * 0.85
    blocked = terrain.blocked_mask()
    rgb[blocked] = BLOCKED
    return rgb.astype(np.uint8)


def tactical_rgb(terrain, searched=None) -> np.ndarray:
    codes = _codes(terrain)
    rgb = np.empty(codes.shape + (3,), dtype=np.uint8)
    rgb[...] = TACTICAL_GROUND
    rgb[np.isin(codes, [TREE, CONIFER, BRUSH])] = TACTICAL_VEG
    rgb[codes == WATER] = (34, 48, 66)
    if searched:
        xs, ys = zip(*searched)
        rgb[list(ys), list(xs)] = TACTICAL_SEARCHED
    rgb[terrain.blocked_mask()] = TACTICAL_BLOCKED
    return rgb


def style_rgb(sim, style: str) -> np.ndarray:
    """[height, width, 3] uint8 picture of a simulation in a presentation style."""
    terrain = sim.terrain
    if style == "heatmap":
        rgb = heatmap_rgb(terrain, sim.belief)
    elif style == "obstacles":
        rgb = obstacle_rgb(terrain)
    elif style == "tactical":
        rgb = tactical_rgb(terrain, sim.mission.searched if sim.mission else None)
    else:
        rgb = terrain_rgb(terrain)
    if sim.belief is not None and sim.belief.excluded.any():
        rgb = rgb.copy()
        rgb[sim.belief.excluded] = (rgb[sim.belief.excluded] * 0.4 + np.array(EXCLUDED) * 0.6).astype(np.uint8)
    return rgb


def style_key(sim, style: str) -> tuple:
    """Changes whenever the picture would (for caching)."""
    belief = sim.belief
    return (style, id(sim.terrain), sim.terrain.version, sim.terrain.max_altitude,
            id(belief), belief.version if belief is not None else -1,
            len(sim.mission.searched) if sim.mission is not None and style == "tactical" else 0)
