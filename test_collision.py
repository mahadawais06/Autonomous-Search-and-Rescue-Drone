"""
Collision prevention: the drone never enters or clips an impassable tile, whether it's a
mountain peak or (under a lowered ceiling) high ground or tall trees, including while
replanning and when the ceiling changes mid-flight.
"""

import math

import numpy as np
import pytest

import config
from grid import Grid
from sim_config import SimConfig
from simulation import Simulation
from target_identifier import CONIFER, EMPTY, MOUNTAIN_TOP, BRUSH


def quiet(**kw):
    return Simulation(log=lambda *_: None, **kw)


def assert_path_is_safe(sim, start: int = 0):
    """Every tile flown since traveled_path[start] is free, and every step between them safe."""
    path = sim.traveled_path[start:]
    t = sim.terrain
    for tile in path:
        assert not t.is_blocked(tile), f"entered blocked tile {tile} ({t.blocked_by(tile)})"
    for a, b in zip(path, path[1:]):
        if a == b:
            continue
        assert t.safe_step(a, b), f"unsafe step {a} -> {b}"


def test_grid_neighbours_never_cut_a_blocked_corner():
    g = Grid(3, 3, obstacle_ratio=0)
    g.grid[0][1] = 1                    # blocked tile above the middle
    n = set(g.get_neighbors(1, 1))
    assert (1, 0) not in n
    assert (0, 0) not in n and (2, 0) not in n     # diagonals past the blocked tile
    assert (0, 2) in n and (2, 2) in n


def test_terrain_safe_step_rejects_corner_cutting_and_jumps():
    sim = quiet(width=5, height=5, seed=1)
    t = sim.terrain
    t.terrain = [[EMPTY] * 5 for _ in range(5)]
    t.terrain[1][2] = MOUNTAIN_TOP
    t.version += 1
    assert not t.safe_step((2, 2), (2, 1))
    assert not t.safe_step((1, 2), (2, 1))
    assert not t.safe_step((2, 2), (3, 1))      # clips (2, 1)
    assert t.safe_step((2, 2), (3, 3))
    assert not t.safe_step((0, 0), (2, 2))      # not a neighbour


def tall_tile(sim):
    """A vegetated tile and the metres its top (plus clearance) needs."""
    t = sim.terrain
    for y in range(t.height):
        for x in range(t.width):
            if t.terrain[y][x] == CONIFER and t.vegetation_height(x, y) >= 20:
                return (x, y), t._obstacle_metres(x, y) + t.min_clearance
    pytest.skip("no tall conifers on this map")


def test_tall_conifers_block_under_a_low_ceiling_but_not_above_it():
    sim = quiet(width=60, height=45, seed=3)
    tile, need = tall_tile(sim)
    t = sim.terrain
    t.max_altitude = math.floor(need) - 1
    assert t.is_blocked(tile)
    assert "conifer" in t.blocked_by(tile).lower() or "terrain" in t.blocked_by(tile)
    assert t.blocked_mask()[tile[1], tile[0]]
    t.max_altitude = math.ceil(need) + 1
    if t.terrain[tile[1]][tile[0]] not in (MOUNTAIN_TOP,):
        assert not t.is_blocked(tile)


def test_tree_height_counts_not_just_ground():
    sim = quiet(width=60, height=45, seed=3)
    tile, need = tall_tile(sim)
    t = sim.terrain
    ground_only = t._tile_metres(*tile) + t.min_clearance
    t.max_altitude = (ground_only + need) / 2           # ground fits, trees don't
    assert t.is_blocked(tile)


def test_default_ceiling_blocks_exactly_the_peaks():
    sim = quiet(width=50, height=40, seed=3)
    t = sim.terrain
    assert t.max_altitude == config.DRONE_MAX_ALTITUDE
    from world import BLOCKING_TILES
    codes = np.array(t.terrain)
    assert (t.blocked_mask() == np.isin(codes, list(BLOCKING_TILES))).all()


def test_lower_ceiling_blocks_more():
    a = quiet(width=50, height=40, seed=3, config=SimConfig(max_altitude=400))
    b = quiet(width=50, height=40, seed=3, config=SimConfig(max_altitude=200))
    assert b.terrain.blocked_mask().sum() > a.terrain.blocked_mask().sum()


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("ceiling", [400.0, 220.0])
def test_random_missions_never_enter_or_clip_obstacles(seed, ceiling):
    sim = quiet(width=45, height=35, seed=seed, config=SimConfig(max_altitude=ceiling, battery_capacity=900))
    sim.post_lkp_setup((22, 17))
    assert not sim.terrain.is_blocked(sim.start)
    over_ceiling_ok = ceiling >= config.DRONE_MAX_ALTITUDE   # see test below
    steps = 0
    while sim.mission_summary is None and not sim.landed and sim.elapsed < 150 and sim.outcome is None:
        sim.update(0.1)
        steps += 1
        pos = sim.drone.pos
        assert not sim.terrain.is_blocked(pos)
        floor = sim.altitude_floor()
        assert sim.drone.altitude >= floor - 1e-6, "flew below the clearance over the ground/trees"
        if not sim.flying_low:
            start, end, _ = sim.drone_visual()
            assert sim.drone.altitude >= sim.terrain.safe_altitude(start, end) - 1e-6
        if sim.under_canopy:
            assert sim.drone.altitude <= sim.altitude_ceiling() + 1e-6, "flew up into the branches"
        if not over_ceiling_ok:
            assert sim.drone.altitude <= ceiling + 1e-6, "flew above the ceiling"
    assert_path_is_safe(sim)
    assert sim.collisions_prevented == 0, "the planner offered a step the guard had to refuse"


def test_lowering_the_ceiling_mid_flight_reroutes_safely():
    sim = quiet(width=45, height=35, seed=3, config=SimConfig(battery_capacity=900))
    sim.post_lkp_setup((22, 17))
    sim.run_headless(max_seconds=20)
    for metres in (300, 250, 200, 175):
        sim.set_max_altitude(metres)            # may be refused if it would trap the drone
        flown = len(sim.traveled_path)          # (tiles flown before were legal under the old ceiling)
        sim.run_headless(max_seconds=sim.elapsed + 15)
        assert not sim.terrain.is_blocked(sim.drone.pos)
        assert_path_is_safe(sim, max(0, flown - 1))
    assert (np.array(sim.grid.grid, dtype=bool) == sim.terrain.blocked_mask()).all()


def test_a_ceiling_that_would_trap_the_drone_is_refused():
    sim = quiet(width=45, height=35, seed=3)
    sim.post_lkp_setup((22, 17))
    sim.run_headless(max_seconds=5)
    ok, problem = sim.set_max_altitude(60)       # lower than almost every treetop + clearance
    if not ok:
        assert problem
        assert sim.config.max_altitude == sim.terrain.max_altitude != 60
    else:
        assert not sim.terrain.is_blocked(sim.drone.pos)


def test_start_is_never_in_an_obstacle():
    for seed in range(5):
        sim = quiet(width=40, height=30, seed=seed, config=SimConfig(max_altitude=200))
        sim.post_lkp_setup((20, 15))
        assert not sim.terrain.is_blocked(sim.start)
        assert len(sim.terrain.reachable_from(sim.start)) > 50


def test_rover_refuses_a_step_into_a_tile_that_became_blocked():
    sim = quiet(width=30, height=20, seed=1, config=SimConfig(battery_capacity=900))
    sim.post_lkp_setup((15, 10))
    sim.run_headless(max_seconds=3)
    route = sim.drone.route
    if route is None or route.next_cell is None:
        pytest.skip("drone not moving")
    nxt = route.next_cell
    sim.terrain.terrain[nxt[1]][nxt[0]] = MOUNTAIN_TOP   # appears without the planner knowing
    sim.terrain.version += 1
    sim.run_headless(max_seconds=sim.elapsed + 10)
    assert nxt not in sim.traveled_path[-50:] or not sim.terrain.is_blocked(nxt)
