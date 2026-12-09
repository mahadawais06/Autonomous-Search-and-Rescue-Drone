"""
PBI-16: terrain priors.

Priors say how likely a person is to be on each terrain.
The starting probability map uses them and adds up to 1.
"""

import pytest

from target_identifier import (
    EMPTY, TREE, MOUNTAIN, BIG_MOUNTAIN, BIG_MOUNTAIN_PART, WATER, SAND,
    TERRAIN_PRIORS, terrain_prior, starting_probabilities,
)


def make_grid(tile, width=5, height=5):
    return [[tile for _ in range(width)] for _ in range(height)]


def test_every_terrain_has_a_prior():
    for tile in (EMPTY, TREE, MOUNTAIN, WATER, SAND):
        assert terrain_prior(tile) == TERRAIN_PRIORS[tile]


def test_big_mountains_use_the_mountain_prior():
    assert terrain_prior(BIG_MOUNTAIN) == TERRAIN_PRIORS[MOUNTAIN]
    assert terrain_prior(BIG_MOUNTAIN_PART) == TERRAIN_PRIORS[MOUNTAIN]


def test_unknown_tile_counts_as_open_ground():
    assert terrain_prior(99) == TERRAIN_PRIORS[EMPTY]


def test_starting_map_adds_up_to_one():
    grid = make_grid(EMPTY)
    grid[0][0] = TREE
    grid[1][1] = WATER
    grid[2][2] = MOUNTAIN
    grid[3][3] = SAND
    probs = starting_probabilities(grid)
    assert sum(sum(row) for row in probs) == pytest.approx(1.0)


def test_starting_map_is_higher_on_likely_terrain():
    grid = make_grid(EMPTY)
    grid[0][0] = TREE       # most likely
    grid[0][1] = MOUNTAIN   # least likely
    probs = starting_probabilities(grid)
    assert probs[0][0] > probs[2][2] > probs[0][1]   # tree > open ground > mountain


def test_flat_map_is_even():
    probs = starting_probabilities(make_grid(EMPTY, 4, 4))
    for row in probs:
        for p in row:
            assert p == pytest.approx(1 / 16)

# --- Probability map edge cases ---

def test_probability_map_without_last_known_position():
    from probability import build_probability_map
    grid = [[0, 1], [0, 0]]
    prob = build_probability_map(grid, [[0, 0], [0, 0]], None)
    assert abs(sum(map(sum, prob)) - 1) < 1e-6
    assert prob[0][0] == prob[1][0] == prob[1][1]   # same terrain, no distance effect


def test_probability_map_handles_big_mountain_tiles():
    from probability import build_probability_map
    from target_identifier import BIG_MOUNTAIN, BIG_MOUNTAIN_PART
    grid = [[BIG_MOUNTAIN, BIG_MOUNTAIN_PART], [BIG_MOUNTAIN_PART, BIG_MOUNTAIN_PART], [0, 0]]
    prob = build_probability_map(grid, [[0, 0]] * 3, (0, 2))
    assert abs(sum(map(sum, prob)) - 1) < 1e-6
