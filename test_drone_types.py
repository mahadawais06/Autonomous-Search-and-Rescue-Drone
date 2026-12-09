"""
Tests for drone types in PBI-16.

Checks that a thermal drone can see better through trees than a
standard one, and that nothing else changes when you switch drones.
"""

from target_identifier import (
    EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP,
    DRONE_TREE_MULTIPLIERS, TREE_FACTOR,
    tree_factor, starting_probabilities,
    get_visibility, inspect, scan,
)


def make_grid(tile, width=5, height=5):
    return [[tile for _ in range(width)] for _ in range(height)]


def test_standard_drone_keeps_the_old_tree_rule():
    assert tree_factor("STANDARD") == TREE_FACTOR


def test_every_drone_type_has_a_factor_between_0_and_1():
    for drone_type in DRONE_TREE_MULTIPLIERS:
        assert 0 < tree_factor(drone_type) <= 1


def test_thermal_sees_better_through_trees():
    grid = make_grid(EMPTY)
    grid[1][2] = TREE
    standard = get_visibility(grid, (2, 0), (2, 3), "S", "STANDARD")
    thermal = get_visibility(grid, (2, 0), (2, 3), "S", "THERMAL")
    assert thermal > standard


def test_drone_type_does_not_matter_without_trees():
    grid = make_grid(EMPTY)
    for drone_type in DRONE_TREE_MULTIPLIERS:
        assert get_visibility(grid, (2, 0), (2, 3), "S", drone_type) == 100


def test_peaks_still_block_every_drone():
    grid = make_grid(EMPTY)
    grid[1][2] = MOUNTAIN_TOP
    for drone_type in DRONE_TREE_MULTIPLIERS:
        assert get_visibility(grid, (2, 0), (2, 3), "S", drone_type) == 0
    grid[1][2] = MOUNTAIN                     # ordinary mountains: the drone sees over them
    for drone_type in DRONE_TREE_MULTIPLIERS:
        assert get_visibility(grid, (2, 0), (2, 3), "S", drone_type) == 100


def test_drone_type_does_not_change_priors():
    grid = make_grid(EMPTY)
    grid[0][0] = TREE
    before = starting_probabilities(grid)
    get_visibility(grid, (2, 0), (2, 3), "S", "THERMAL")
    assert starting_probabilities(grid) == before


def test_thermal_can_identify_through_one_tree():
    # One tree: standard drops to 50 (only UNKNOWN), thermal drops to 80 (identified)
    grid = make_grid(EMPTY)
    grid[1][2] = TREE
    objects = {(2, 3): "PERSON"}
    assert inspect(grid, objects, (2, 0), (2, 3), "STANDARD") == "UNKNOWN"
    assert inspect(grid, objects, (2, 0), (2, 3), "THERMAL") == "PERSON"


def test_hovering_over_an_object_always_identifies_it():
    grid = make_grid(TREE)
    objects = {(2, 2): "PERSON"}
    for drone_type in DRONE_TREE_MULTIPLIERS:
        assert inspect(grid, objects, (2, 2), (2, 2), drone_type) == "PERSON"
        found = scan(grid, objects, (2, 2), "S", drone_type=drone_type)
        assert ((2, 2), "PERSON", 100) in found