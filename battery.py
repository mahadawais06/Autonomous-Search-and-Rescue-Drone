"""
Drone battery: how much flight time is left, and when the drone must fly home.

No pygame here, so it can be tested headless.

Charge is measured in seconds of hovering. Flying uses it faster, and so does
climbing; descending is free. The drone heads home on its own as soon as the
charge left is only just enough to get back with a small reserve.
"""

import heapq
import math

from config import BATTERY_CAPACITY, MOVE_DRAIN, CLIMB_DRAIN, RETURN_RESERVE, RETURN_MARGIN

RATE_SMOOTHING = 10.0   # seconds the drain rate is averaged over, so "time remaining" doesn't jump


class Battery:
    def __init__(self, capacity: float = BATTERY_CAPACITY):
        """
        Args:
            capacity: Seconds the drone can hover on a full charge.
        """
        self.capacity = capacity
        self.charge = capacity
        self.rate = None   # recent charge used per second (None until the first drain)

    @property
    def percent(self) -> float:
        return 100 * self.charge / self.capacity

    @property
    def empty(self) -> bool:
        return self.charge <= 0

    def drain(self, dt: float, speed_fraction: float, climb: float) -> float:
        """
        Use charge for dt seconds of flight. Returns the charge used.

        Args:
            dt: Seconds that passed.
            speed_fraction: Current speed / cruise speed (0 hovering, 1 cruising).
            climb: Metres climbed during dt (negative = descending, which is free).
        """
        used = dt * (1 + MOVE_DRAIN * speed_fraction) + CLIMB_DRAIN * max(0.0, climb)
        self.charge = max(0.0, self.charge - used)
        if dt > 0:
            now = used / dt
            blend = 1 - math.exp(-dt / RATE_SMOOTHING)
            self.rate = now if self.rate is None else self.rate + (now - self.rate) * blend
        return used

    def seconds_left(self) -> float:
        """Flight time left at the recent drain rate (cruising, before any flight data)."""
        rate = self.rate or (1 + MOVE_DRAIN)
        return self.charge / rate

    def needed_to_return(self, tiles_home: float, climb_home: float, speed: float) -> float:
        """
        Charge needed to fly home: the flight (tiles_home tiles at cruise speed, climbing
        climb_home metres on the way) with a RETURN_MARGIN safety margin, plus the landing reserve.
        """
        trip = flight_cost(tiles_home, speed) + CLIMB_DRAIN * climb_home
        return trip * RETURN_MARGIN + RETURN_RESERVE * self.capacity

    def must_return(self, tiles_home: float, climb_home: float, speed: float) -> bool:
        """True once the charge left is only just enough to get home."""
        return self.charge <= self.needed_to_return(tiles_home, climb_home, speed)


def flight_cost(tiles: float, speed: float) -> float:
    """Charge used to fly a distance of `tiles` at cruise speed `speed` (tiles per second)."""
    return tiles / speed * (1 + MOVE_DRAIN)


def routes_home(grid, home: tuple, diagonal_cost: float = 1.0, altitude=None) -> dict:
    """
    For every reachable tile, the shortest flight back to home around obstacles:
    tile -> (distance in tiles, metres climbed on the way).

    Computed once per mission (Dijkstra over the navigation grid), so checking
    "can I still get home?" every frame is just a lookup.

    Args:
        grid: Navigation grid with get_neighbors(x, y) -> free 8-connected neighbours.
        home: (x, y) of the home tile.
        diagonal_cost: Length of a diagonal step (sqrt(2) if diagonals take longer).
        altitude: Optional function (x, y) -> metres the drone flies at over that tile.
            Without it, climbing is not counted.
    """
    dist = {home: 0.0}
    climb = {home: 0.0}
    queue = [(0.0, home)]
    while queue:
        d, here = heapq.heappop(queue)
        if d > dist[here]:
            continue
        x, y = here
        for nx, ny in grid.get_neighbors(x, y):
            step = diagonal_cost if nx != x and ny != y else 1.0
            nd = d + step
            if nd < dist.get((nx, ny), math.inf):
                dist[(nx, ny)] = nd
                # Flying home goes from (nx, ny) to here, so it climbs if here is higher.
                rise = altitude(here) - altitude((nx, ny)) if altitude else 0.0
                climb[(nx, ny)] = climb[here] + max(0.0, rise)
                heapq.heappush(queue, (nd, (nx, ny)))
    return {tile: (dist[tile], climb[tile]) for tile in dist}
