"""
PBI-10: check that the drone finds a path fast.

A click should never make the game slow.
We use the same maps every time so every laptop gets the same test.
We keep the slowest click because that is the one you feel.
"""

import random
import time

import config
from astar import astar
from rover import Rover
from world import TerrainMap

LIMIT_MS = 100        # finding a path must take less than this
SEEDS = range(5)      # we test 5 maps
CLICKS_PER_MAP = 20   # we click 20 times on each map


def make_grid(seed):
    """Make a map. Get the open tiles and the blocked tiles."""
    terrain = TerrainMap(config.MAP_WIDTH, config.MAP_HEIGHT, seed=seed)
    terrain.clear((0, 0))   # the drone starts here so keep it open
    grid = terrain.to_nav_grid()
    free = [(x, y) for y in range(grid.height) for x in range(grid.width) if grid.grid[y][x] == 0]
    blocked = [(x, y) for y in range(grid.height) for x in range(grid.width) if grid.grid[y][x] == 1]
    return grid, free, blocked


def worst_ms(fn, pairs):
    """Do every click. Give back the slowest time."""
    worst = 0.0
    for start, goal in pairs:
        t0 = time.perf_counter()   # start the timer
        fn(start, goal)
        worst = max(worst, (time.perf_counter() - t0) * 1000)   # keep the slowest one
    return worst


def far_pairs(free, rng):
    """Make clicks that go from one corner of the map to the other corner."""
    w, h = config.MAP_WIDTH, config.MAP_HEIGHT
    left = [t for t in free if t[0] < w // 4 and t[1] < h // 4]               # top left corner
    right = [t for t in free if t[0] >= 3 * w // 4 and t[1] >= 3 * h // 4]    # bottom right corner
    if not left or not right:
        return []
    return [(rng.choice(left), rng.choice(right)) for _ in range(CLICKS_PER_MAP)]


def test_astar_far_click_under_limit():
    # A long click across the map must be fast
    for seed in SEEDS:
        grid, free, _ = make_grid(seed)
        pairs = far_pairs(free, random.Random(seed))
        assert worst_ms(lambda s, g: astar(grid, s, g), pairs) < LIMIT_MS, f"seed {seed}"


def test_astar_click_on_mountain_under_limit():
    # Clicking a mountain is the slowest case
    # A* looks at the whole map before it gives up
    for seed in SEEDS:
        grid, free, blocked = make_grid(seed)
        if not blocked:
            continue   # this map has no mountains so skip it
        rng = random.Random(seed)
        pairs = [(rng.choice(free), rng.choice(blocked)) for _ in range(CLICKS_PER_MAP)]
        assert worst_ms(lambda s, g: astar(grid, s, g), pairs) < LIMIT_MS, f"seed {seed}"


def test_full_click_under_limit():
    # Do what the game does when you click
    # First it checks if the drone can get there
    # Then the drone takes its first step
    def click(start, goal):
        rover = Rover(grid, start, goal, sensor_radius=config.DRONE_SENSOR_RADIUS,
                      speed=config.DRONE_SPEED)
        if rover.is_goal_reachable():
            rover.step()

    for seed in SEEDS:
        grid, free, _ = make_grid(seed)
        pairs = far_pairs(free, random.Random(seed))
        assert worst_ms(click, pairs) < LIMIT_MS, f"seed {seed}"

# --- Smooth frames ---

def test_lidar_scan_sees_the_same_spots_without_checking_the_whole_range():
    from sensor import LidarSensor

    class Grid:
        def __init__(self, width, height, rng):
            self.width, self.height = width, height
            self.grid = [[rng.randint(0, 1) for _ in range(width)] for _ in range(height)]

    def every_spot_in_range(grid, radius, x, y):          # the slow way: check every spot in range
        seen = {}
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                nx, ny = x + dx, y + dy
                if abs(dx) + abs(dy) <= radius and 0 <= nx < grid.width and 0 <= ny < grid.height:
                    seen[(nx, ny)] = grid.grid[ny][nx]
        return seen

    rng = random.Random(1)
    for _ in range(100):
        grid = Grid(rng.randint(1, 25), rng.randint(1, 25), rng)
        radius = rng.choice([0, 1, 4, 10, 100])
        x, y = rng.randrange(grid.width), rng.randrange(grid.height)
        assert LidarSensor(radius).scan(grid, x, y) == every_spot_in_range(grid, radius, x, y)

    # The drone's lidar reaches the whole map: one scan must not cost a stutter.
    grid = Grid(100, 80, rng)
    t0 = time.perf_counter()
    LidarSensor(config.DRONE_SENSOR_RADIUS).scan(grid, 50, 40)
    assert (time.perf_counter() - t0) * 1000 < 8


def test_outside_of_covers_everything_but_the_middle():
    import pygame
    from renderer import outside_of
    outer, inner = pygame.Rect(0, 0, 100, 60), pygame.Rect(30, 10, 50, 40)
    areas = outside_of(outer, inner)
    covered = {(x, y) for a in areas for x in range(a.left, a.right) for y in range(a.top, a.bottom)}
    expected = {(x, y) for x in range(100) for y in range(60) if not inner.collidepoint(x, y)}
    assert covered == expected
    assert sum(a.width * a.height for a in areas) == len(expected)     # no overlaps
    assert outside_of(outer, pygame.Rect(200, 200, 5, 5)) == [outer]  # nothing in the way
