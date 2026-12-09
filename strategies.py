"""
Search strategies: how the drone picks where to fly next when nobody tells it.

Every strategy offers candidate goals, best first, each with a score (used to decide when a
replan is worth it) and a human-readable reason (for the drone's dialogue). Strategies only
ever offer tiles the drone can reach, never excluded or already-cleared ones, so a goal can't
be inside an obstacle. Each simulation has its own strategy object (they keep state, e.g. how
far along a sweep they are), so simulations never share one. No pygame here.
"""

import math
from dataclasses import dataclass

import numpy as np

from probability import DISTANCE_WEIGHT

LANE_SPACING = 4          # tiles between sweep lanes / spiral rings (the camera cone is 5 tiles wide)
WAYPOINT_STEP = 6         # tiles between waypoints along a lane
DENSITY_RADIUS = 1        # a goal is scored by the probability within this many tiles of it


@dataclass
class Goal:
    tile: tuple
    score: float          # higher is better; comparable within one strategy
    density: float        # share of the probability within DENSITY_RADIUS of the tile
    reason: str
    order: int = -1       # pattern strategies: which waypoint this is


def octile(a: tuple, b: tuple) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)


def neighbourhood_mass(p: np.ndarray, radius: int = DENSITY_RADIUS) -> np.ndarray:
    """Sum of p over the (2r+1) x (2r+1) block around each tile (what one visit can cover)."""
    padded = np.pad(p, radius)
    h, w = p.shape
    total = np.zeros_like(p)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            total += padded[dy:dy + h, dx:dx + w]
    return total


class Strategy:
    key = "base"
    label = "Base"
    opportunistic = True    # switches goals when a much better one appears

    def candidates(self, sim, limit: int = 12) -> list:
        raise NotImplementedError

    def score(self, sim, tile: tuple) -> float:
        """Current score of a goal tile (to see if the current plan went stale)."""
        raise NotImplementedError

    def reached(self, goal: Goal):
        """The drone reached (or gave up on) this goal."""

    @staticmethod
    def _open_mask(sim) -> np.ndarray:
        """True where a goal may be: reachable, not excluded, not cleared, not known unreachable."""
        belief = sim.belief
        mask = np.zeros((belief.height, belief.width), dtype=bool)
        reachable = sim.reachable_tiles()
        if reachable:
            xs, ys = zip(*reachable)
            mask[list(ys), list(xs)] = True
        mask &= ~belief.excluded
        mask &= belief.miss > 0.05
        for x, y in sim.unreachable:
            mask[y, x] = False
        x, y = sim.drone.pos
        mask[y, x] = False
        return mask


class ProbabilityStrategy(Strategy):
    """
    Greedy: the tile whose neighbourhood would clear the most probability if visited (its
    probability x how likely a look there spots someone), discounted by distance. Weighing by
    the chance of detection keeps the drone from circling over dense canopy it can barely see
    into while open ground with almost as much probability waits.
    """
    key = "probability"
    label = "Probability"

    def _scores(self, sim):
        p = sim.belief.p
        pod = getattr(sim, "expected_pod", None)
        gain = neighbourhood_mass(p * pod if pod is not None else p)
        density = neighbourhood_mass(p)
        h, w = density.shape
        ys, xs = np.mgrid[0:h, 0:w]
        px, py = sim.drone.pos
        dist = np.maximum(np.abs(xs - px), np.abs(ys - py))
        self._gain = gain
        return gain / (1 + DISTANCE_WEIGHT * dist), density, dist

    def candidates(self, sim, limit: int = 12) -> list:
        scores, density, dist = self._scores(sim)
        mask = self._open_mask(sim)
        if not mask.any():
            return []
        flat = np.where(mask, scores, -1.0).ravel()
        count = min(limit, int(mask.sum()))
        best = np.argpartition(-flat, count - 1)[:count]
        best = best[np.argsort(-flat[best])]
        goals = []
        w = density.shape[1]
        for i in best:
            y, x = divmod(int(i), w)
            reason = (f"best place to search next: {density[y, x]:.1%} of the probability is within a tile "
                      f"of it and a pass there should clear {self._gain[y, x]:.1%}; {int(dist[y, x])} tiles away")
            goals.append(Goal((x, y), float(scores[y, x]), float(density[y, x]), reason))
        return goals

    def score(self, sim, tile: tuple) -> float:
        scores, _, _ = self._scores(sim)
        x, y = tile
        return float(scores[y, x])


class PatternStrategy(Strategy):
    """Visits a fixed list of waypoints in order, skipping ones that are cleared or excluded."""
    opportunistic = False

    def __init__(self):
        self.waypoints = None
        self.index = 0

    def _make_waypoints(self, sim) -> list:
        raise NotImplementedError

    def _usable(self, sim, tile, mask):
        """tile if it's a usable goal, else the nearest usable tile within 2, else None."""
        x, y = tile
        if mask[y, x]:
            return tile
        h, w = mask.shape
        best = None
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and mask[ny, nx]:
                    d = max(abs(dx), abs(dy))
                    if best is None or d < best[0]:
                        best = (d, (nx, ny))
        return best[1] if best else None

    def candidates(self, sim, limit: int = 12) -> list:
        if self.waypoints is None:
            self.waypoints = self._make_waypoints(sim)
        mask = self._open_mask(sim)
        density = neighbourhood_mass(sim.belief.p)
        goals = []
        i = self.index
        while i < len(self.waypoints) and len(goals) < limit:
            tile = self._usable(sim, self.waypoints[i], mask)
            if tile is not None:
                if not goals:
                    self.index = i          # everything before this is done or skipped
                total = len(self.waypoints)
                goals.append(Goal(tile, 1.0 / (1 + len(goals)), float(density[tile[1], tile[0]]),
                                  f"{self.label.lower()} pattern, waypoint {i + 1} of {total}", order=i))
            i += 1
        if not goals:
            self.index = len(self.waypoints)
        return goals

    def reached(self, goal: Goal):
        """The drone reached (or gave up on) this goal: carry on from the waypoint after it."""
        if goal is not None and goal.order >= 0:
            self.index = max(self.index, goal.order + 1)

    def score(self, sim, tile: tuple) -> float:
        return 1.0


class LawnmowerStrategy(PatternStrategy):
    """Back-and-forth lanes over the whole map, along its longer side."""
    key = "lawnmower"
    label = "Sweep"

    def _make_waypoints(self, sim) -> list:
        w, h = sim.terrain.width, sim.terrain.height
        start = sim.drone.pos
        horizontal = w >= h
        lanes = list(range(LANE_SPACING // 2, h if horizontal else w, LANE_SPACING))
        along = list(range(0, w if horizontal else h, WAYPOINT_STEP)) + [(w if horizontal else h) - 1]
        along = sorted(set(along))
        # Start from the corner nearest the drone.
        if abs(start[1 if horizontal else 0] - lanes[-1]) < abs(start[1 if horizontal else 0] - lanes[0]):
            lanes.reverse()
        if abs(start[0 if horizontal else 1] - along[-1]) < abs(start[0 if horizontal else 1] - along[0]):
            along.reverse()
        points = []
        for i, lane in enumerate(lanes):
            row = along if i % 2 == 0 else along[::-1]
            points += [(a, lane) if horizontal else (lane, a) for a in row]
        return points


class SpiralStrategy(PatternStrategy):
    """A square spiral out from the last known position (or the launch point)."""
    key = "spiral"
    label = "Spiral"

    def _make_waypoints(self, sim) -> list:
        w, h = sim.terrain.width, sim.terrain.height
        cx, cy = sim.lkp if sim.lkp is not None else sim.drone.pos
        points, ring = [], 1
        while ring * LANE_SPACING <= max(w, h) + LANE_SPACING:
            r = ring * LANE_SPACING
            corners = [(cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r), (cx - r, cy - r), (cx + r, cy - r)]
            for (ax, ay), (bx, by) in zip(corners, corners[1:]):
                steps = max(1, int(max(abs(bx - ax), abs(by - ay)) / WAYPOINT_STEP))
                for s in range(steps):
                    x = round(ax + (bx - ax) * s / steps)
                    y = round(ay + (by - ay) * s / steps)
                    if 0 <= x < w and 0 <= y < h:
                        points.append((x, y))
            ring += 1
        return points


STRATEGY_CLASSES = {cls.key: cls for cls in (ProbabilityStrategy, LawnmowerStrategy, SpiralStrategy)}


def make_strategy(key: str) -> Strategy:
    """A new strategy object (never shared between simulations)."""
    return STRATEGY_CLASSES.get(key, ProbabilityStrategy)()
