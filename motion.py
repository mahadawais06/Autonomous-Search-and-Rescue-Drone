"""
Motion math for smooth drone movement. No pygame here, so it can be tested headless.

Positions are (x, y) in tiles and can be fractional between two tiles.
"""

import math

import numpy as np


def lerp(a: float, b: float, t: float) -> float:
    """Blend from a (t = 0) to b (t = 1)."""
    return a + (b - a) * t


def lerp_point(p: tuple, q: tuple, t: float) -> tuple:
    """Blend from point p (t = 0) to point q (t = 1)."""
    return (lerp(p[0], q[0], t), lerp(p[1], q[1], t))



# --- Turning ---

# Screen angle of each heading in degrees, counterclockwise from east.
# North is up on the screen, so N = 90 and S = 270.
HEADING_ANGLES = {
    "E": 0, "NE": 45, "N": 90, "NW": 135,
    "W": 180, "SW": 225, "S": 270, "SE": 315,
}


def angle_difference(current: float, target: float) -> float:
    """Signed shortest turn from current to target, in degrees (-180 to 180)."""
    return (target - current + 180) % 360 - 180


def turn_toward(current: float, target: float, max_step: float) -> float:
    """
    Turn from current toward target by at most max_step degrees,
    always the shorter way around. Returns an angle from 0 to 360.
    """
    difference = angle_difference(current, target)
    if abs(difference) <= max_step:
        return target % 360
    step = max_step if difference > 0 else -max_step
    return (current + step) % 360


def ease_angle(current: float, target: float, dt: float,
               smoothing: float, max_rate: float) -> float:
    """
    Turn from current toward target the shorter way: quickly at first, easing into the
    final angle over about `smoothing` seconds, but never faster than max_rate degrees
    per second. Frame-rate independent. Returns an angle from 0 to 360.
    """
    difference = angle_difference(current, target)
    if abs(difference) < 0.5:
        return target % 360
    step = difference * (1 - math.exp(-dt / smoothing)) if smoothing > 0 else difference
    limit = max_rate * dt
    step = max(-limit, min(limit, step))
    return (current + step) % 360


def look_ahead_angle(points: list, distance: float):
    """
    Screen angle (degrees, counterclockwise from east) from points[0] toward the spot
    `distance` tiles along the path through points, or None if the path is too short.
    Facing a little ahead makes the drone turn into a corner before it reaches it.
    """
    if len(points) < 2:
        return None
    start = points[0]
    left = distance
    target = start
    for a, b in zip(points, points[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg >= left:
            t = left / seg if seg else 0.0
            target = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            break
        left -= seg
        target = b
    dx, dy = target[0] - start[0], target[1] - start[1]
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(-dy, dx)) % 360   # screen y grows downward


# --- Smooth view cone (drawing only) ---

from target_identifier import DIRECTIONS

# Headings in order of angle, counterclockwise from east, for blending between neighbors.
ANGLE_ORDER = sorted(HEADING_ANGLES, key=HEADING_ANGLES.get)
CONE_SOFTNESS = 0.5   # tiles over which the cone's edge fades from full to none


def _cone_margin(dx: float, dy: float, heading: str, depth: int, half_width: int) -> float:
    """
    How far inside (positive) or outside (negative) the cone for `heading` a point is,
    measured from the drone. Matches target_identifier.get_fov_cells exactly at
    whole-tile positions: every scanned cell is inside, every other cell outside.
    """
    ux, uy = DIRECTIONS[heading]
    if ux == 0 or uy == 0:
        # Straight cone: rows widen by one tile per step, up to half_width.
        forward = dx * ux + dy * uy
        side = abs(-dx * uy + dy * ux)
        return min(forward - 0.5 - side, half_width + 0.5 - side, depth + 0.5 - forward)
    # Diagonal cone, in units of one diagonal step.
    forward = (dx * ux + dy * uy) / 2
    side = abs(-dx * uy + dy * ux) / 2
    return min(forward - 0.5 - side, half_width / 2 + 0.25 - side, depth + 0.5 - forward - side)


def cone_weights(pos: tuple, angle: float, grid_size: tuple,
                 depth: int = 5, half_width: int = 2) -> dict:
    """
    How much of each tile the drawn view cone covers (0 to 1), for a drone drawn at
    pos (may be between tiles) facing angle (may be between headings).
    Between two of the 8 headings, the two cone shapes are blended.
    """
    width, height = grid_size
    step = (angle % 360) / 45
    first = int(step) % 8
    blend = step - int(step)
    shapes = [(ANGLE_ORDER[first], 1 - blend), (ANGLE_ORDER[(first + 1) % 8], blend)]

    reach = depth + 2
    cx, cy = round(pos[0]), round(pos[1])
    weights = {}
    for y in range(max(0, cy - reach), min(height, cy + reach + 1)):
        for x in range(max(0, cx - reach), min(width, cx + reach + 1)):
            total = 0.0
            for heading, share in shapes:
                if share == 0:
                    continue
                margin = _cone_margin(x - pos[0], y - pos[1], heading, depth, half_width)
                total += share * max(0.0, min(1.0, 0.5 + margin / CONE_SOFTNESS))
            if total > 0.01:
                weights[(x, y)] = total
    return weights



CONE_EDGE = 0.12   # tiles over which the smooth drawn cone's outline fades (anti-aliasing)


def _cone_margin_grid(dx, dy, heading: str, depth: int, half_width: int):
    """_cone_margin for whole arrays of points at once (numpy)."""
    ux, uy = DIRECTIONS[heading]
    if ux == 0 or uy == 0:
        forward = dx * ux + dy * uy
        side = np.abs(-dx * uy + dy * ux)
        return np.minimum(np.minimum(forward - 0.5 - side, half_width + 0.5 - side),
                          depth + 0.5 - forward)
    forward = (dx * ux + dy * uy) / 2
    side = np.abs(-dx * uy + dy * ux) / 2
    return np.minimum(np.minimum(forward - 0.5 - side, half_width / 2 + 0.25 - side),
                      depth + 0.5 - forward - side)


def cone_field(pos: tuple, angle: float, left: int, top: int, cols: int, rows: int,
               detail: int, depth: int = 5, half_width: int = 2):
    """
    The drawn view cone as a smooth shape instead of whole tiles: brightness (0 to 1) at
    `detail` x `detail` points per tile, for the block of tiles starting at (left, top).
    Same outline as cone_weights (so it covers the scanned tiles) but with clean,
    anti-aliased edges, dimming toward the far end like beam_brightness.
    Returns an array of shape (rows * detail, cols * detail), indexed [y, x].
    """
    offsets = (np.arange(cols * detail) + 0.5) / detail - 0.5
    xs = left + offsets
    ys = top + (np.arange(rows * detail) + 0.5) / detail - 0.5
    dx = xs[np.newaxis, :] - pos[0]
    dy = ys[:, np.newaxis] - pos[1]
    step = (angle % 360) / 45
    first = int(step) % 8
    blend = step - int(step)
    coverage = np.zeros((rows * detail, cols * detail))
    for heading, share in ((ANGLE_ORDER[first], 1 - blend), (ANGLE_ORDER[(first + 1) % 8], blend)):
        if share > 0:
            margin = _cone_margin_grid(dx, dy, heading, depth, half_width)
            coverage += share * np.clip(0.5 + margin / CONE_EDGE, 0.0, 1.0)
    distance = np.hypot(dx, dy)
    beam = 1 - (1 - BEAM_FAR) * np.clip((distance - 1) / depth, 0.0, 1.0)
    return coverage * beam


def fade_field(current, target, dt: float,
               fade_in: float = None, fade_out: float = None):
    """fade_toward for whole arrays at once: quick to light up, slow to fade."""
    fade_in = CONE_FADE_IN if fade_in is None else fade_in
    fade_out = CONE_FADE_OUT if fade_out is None else fade_out
    keep = np.where(target > current, math.exp(-dt / fade_in), math.exp(-dt / fade_out))
    return target + (current - target) * keep


# --- Cone fading (drawing only) ---

CONE_FADE_IN = 0.05    # seconds: tiles entering the cone light up quickly
CONE_FADE_OUT = 0.10   # seconds: tiles leaving the cone fade slowly, leaving a soft trail
BEAM_FAR = 0.6        # brightness at the far end of the cone (1.0 = next to the drone)


def fade_toward(current: float, target: float, dt: float,
                fade_in: float = CONE_FADE_IN, fade_out: float = CONE_FADE_OUT) -> float:
    """
    Ease a shade from current toward target over time, never overshooting.
    Brightening uses fade_in, dimming uses fade_out (roughly the seconds to close
    most of the gap). Frame-rate independent: two half-frames equal one whole frame.
    """
    time_constant = fade_in if target > current else fade_out
    if time_constant <= 0:
        return target
    return target + (current - target) * math.exp(-dt / time_constant)


def beam_brightness(distance: float, depth: int = 5) -> float:
    """Brightness of the cone at a distance from the drone: full nearby, BEAM_FAR at the far end."""
    t = max(0.0, min(1.0, (distance - 1) / depth))
    return 1 - (1 - BEAM_FAR) * t
