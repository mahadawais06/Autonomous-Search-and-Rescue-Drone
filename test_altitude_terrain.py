"""Natural terrain the drone flies through: peaks too high to clear, tree heights, fields, trails,
the landscape choices on the setup screen, and the foxes and rocks mixed in."""

import numpy as np

import config
from simulation import Simulation
from target_identifier import (EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP, WATER, FIELD, TRAIL,
                               BLOCKING_TILES, place_objects, OBJECT_TERRAIN, DEFAULT_OBJECT_COUNTS,
                               is_person, object_counts)
from world import TerrainMap, TREE_LINE, ROCK_LINE
import world


def natural_maps(n=5, size=(50, 40)):
    return [TerrainMap(*size, seed=seed) for seed in range(n)]


def metres(tm):
    return np.array([[tm._tile_metres(x, y) for x in range(tm.width)] for y in range(tm.height)])


def test_ground_the_drone_cant_clear_is_a_peak():
    for tm in natural_maps():
        codes, m = np.array(tm.terrain), metres(tm)
        too_high = m + config.MIN_CLEARANCE > config.DRONE_MAX_ALTITUDE
        assert too_high.any()                                   # every map has a mountain over 400 m
        assert (codes[too_high & (codes != WATER)] == MOUNTAIN_TOP).all()
        assert (m[codes == MOUNTAIN_TOP] + config.MIN_CLEARANCE > config.DRONE_MAX_ALTITUDE).all()


def test_peaks_are_a_small_part_of_the_map():
    shares = [(np.array(tm.terrain) == MOUNTAIN_TOP).mean() for tm in natural_maps(8)]
    assert 0.01 < np.mean(shares) < 0.12


def test_rock_and_trees_follow_their_height_bands():
    for tm in natural_maps():
        codes, m = np.array(tm.terrain), metres(tm)
        assert (m[codes == MOUNTAIN] > ROCK_LINE).all()
        assert (m[codes == TREE] <= TREE_LINE).all()


def test_vegetation_heights_vary_and_only_vegetation_has_them():
    from target_identifier import VEGETATION, VEGETATION_TILES, CONIFER
    for tm in natural_maps():
        codes, trees = np.array(tm.terrain), np.array(tm.tree_height)
        assert (trees[~np.isin(codes, list(VEGETATION_TILES))] == 0).all()
        for code in VEGETATION_TILES:
            if (codes == code).any():
                low, high = VEGETATION[code]["height"]
                assert trees[codes == code].min() >= low and trees[codes == code].max() <= high
        forest = np.isin(codes, [TREE, CONIFER])
        assert trees[forest].max() - trees[forest].min() >= 10


def test_maps_have_fields_and_trails():
    for tm in natural_maps():
        codes = np.array(tm.terrain)
        assert (codes == FIELD).any() and (codes == TRAIL).any()
        assert tm.trails


def flat_map():
    """7 x 7 flat ground at lake level."""
    tm = TerrainMap(7, 7, seed=0)
    low = config.MIN_ELEVATION + world.WATER_LEVEL * (config.MAX_ELEVATION - config.MIN_ELEVATION)
    tm.elevation = [[low] * 7 for _ in range(7)]
    tm.terrain = [[EMPTY] * 7 for _ in range(7)]
    tm.tree_height = [[0] * 7 for _ in range(7)]
    tm.version += 1
    return tm, low


def test_tall_trees_make_the_drone_fly_higher():
    tm, _ = flat_map()
    before = tm.flight_altitude((3, 3))
    tm.terrain[3][3], tm.tree_height[3][3] = TREE, 35
    tm.version += 1
    assert tm.flight_altitude((3, 3)) == before + 35
    assert tm.obstacle_altitude((3, 3)) == 35


def test_drone_never_flies_above_its_ceiling():
    tm, low = flat_map()
    for y in range(7):                                          # a 600 m wall in the middle
        tm.elevation[y][3] = low + 60
        tm.terrain[y][3] = MOUNTAIN_TOP
    tm.elevation[3][1] = low + 33                               # a 330 m hill next to it
    tm.version += 1
    for pos in [(1, 3), (2, 3), (2.5, 2.5), (0, 0)]:
        assert tm.flight_altitude(pos) <= config.DRONE_MAX_ALTITUDE
    assert tm.flight_altitude((1, 3)) == config.DRONE_MAX_ALTITUDE   # 330 + 60 would be too high


def test_clearing_a_peak_turns_it_into_a_pass_the_drone_can_clear():
    tm, low = flat_map()
    tm.elevation[3][3], tm.terrain[3][3] = low + 60, MOUNTAIN_TOP
    tm.clear((3, 3))
    assert tm.terrain[3][3] == EMPTY
    assert tm._tile_metres(3, 3) + config.CRUISE_HEIGHT + config.MIN_CLEARANCE <= config.DRONE_MAX_ALTITUDE


def test_drone_goes_around_a_mountain_too_high_to_clear():
    sim = Simulation(7, 7, seed=0, log=lambda *_: None)
    low = config.MIN_ELEVATION + world.WATER_LEVEL * (config.MAX_ELEVATION - config.MIN_ELEVATION)
    sim.terrain.elevation = [[low] * 7 for _ in range(7)]
    sim.terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    for y in range(6):                                          # 500 m ridge, open at the bottom
        sim.terrain.elevation[y][3] = low + 50
        sim.terrain.terrain[y][3] = MOUNTAIN_TOP
    sim.new_mission({})
    sim.coverage_done = True
    sim.send_drone((6, 0))
    visited, highest = set(), 0
    for _ in range(64 * 20):
        sim.update(1 / 64)
        visited.add(sim.drone.pos)
        highest = max(highest, sim.drone.altitude)
    assert sim.drone.pos == (6, 0)
    assert not any(sim.terrain.terrain[y][x] in BLOCKING_TILES for x, y in visited)
    assert (3, 6) in visited                                    # through the gap below the ridge
    assert highest <= config.DRONE_MAX_ALTITUDE


# --- Landscape choices (setup screen) ---

def share(tm, code):
    return (np.array(tm.terrain) == code).mean()


def test_forest_mixed_and_plains_change_how_much_forest_there_is():
    for seed in range(3):
        forest, mixed, plains = (TerrainMap(50, 40, seed=seed, cover=c) for c in ("FOREST", "MIXED", "PLAINS"))
        assert share(forest, TREE) > share(mixed, TREE) > share(plains, TREE)
        assert share(plains, EMPTY) + share(plains, FIELD) > share(forest, EMPTY) + share(forest, FIELD)


def test_mud_fields_and_trails_can_be_left_out():
    for seed in range(3):
        tm = TerrainMap(50, 40, seed=seed, fields=False, trails=False)
        assert share(tm, FIELD) == 0 and share(tm, TRAIL) == 0
        assert tm.trails == []
        assert share(TerrainMap(50, 40, seed=seed, fields=False), TRAIL) > 0   # only what was turned off


def test_landscape_choices_stay_for_every_new_map():
    sim = Simulation(30, 30, seed=1, log=lambda *_: None, landscape={"cover": "PLAINS", "trails": False})
    for _ in range(3):
        sim.regenerate()
        assert sim.terrain.cover == "PLAINS" and not sim.terrain.trails_on
        assert share(sim.terrain, TRAIL) == 0


# --- Foxes and rocks ---

def test_missions_have_plenty_of_foxes_and_rocks_and_more_on_bigger_maps():
    assert set(DEFAULT_OBJECT_COUNTS) == {"PERSON", "ANIMAL", "ROCK"}       # no other kinds
    small, default, big = object_counts(20, 20), object_counts(50, 40), object_counts(100, 100)
    assert default["ANIMAL"] == DEFAULT_OBJECT_COUNTS["ANIMAL"] >= 6
    assert big["ROCK"] > default["ROCK"] > small["ROCK"] >= 3
    assert small["PERSON"] == default["PERSON"] == big["PERSON"] == 1

    sim = Simulation(50, 40, seed=2, log=lambda *_: None)
    sim.post_lkp_setup((25, 20))
    kinds = list(sim.mission.objects.values())
    assert kinds.count("ANIMAL") == DEFAULT_OBJECT_COUNTS["ANIMAL"]
    assert kinds.count("ROCK") == DEFAULT_OBJECT_COUNTS["ROCK"]


def test_foxes_stay_out_of_lakes_and_rocks_like_slopes():
    grid = [[WATER] * 10 for _ in range(4)] + [[MOUNTAIN] * 10 for _ in range(3)] + [[EMPTY] * 10 for _ in range(3)]
    on_slopes = 0
    for seed in range(20):
        objects = place_objects(grid, {"ANIMAL": 3, "ROCK": 3}, seed=seed)
        assert all(grid[y][x] != WATER for (x, y), kind in objects.items() if kind == "ANIMAL")
        on_slopes += sum(grid[y][x] == MOUNTAIN for (x, y), kind in objects.items() if kind == "ROCK")
    assert on_slopes > 30                       # 30% of the map, but over half the rocks
