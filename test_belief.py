"""The Bayesian probability map: observations, boost, set exact, exclude, include."""

import numpy as np
import pytest

from belief import BeliefMap, detection_probability, MAX_POD, MIN_MISS


def uniform(w=4, h=3):
    return BeliefMap(np.ones((h, w)))


def test_starts_as_the_normalized_prior():
    b = BeliefMap([[1, 3], [0, 4]])
    assert b.p.sum() == pytest.approx(1.0)
    assert b.at((1, 0)) == pytest.approx(3 / 8)
    assert b.at((0, 1)) == 0.0


def test_allowed_mask_zeroes_unreachable_tiles():
    b = BeliefMap(np.ones((2, 2)), allowed=[[True, False], [True, True]])
    assert b.at((1, 0)) == 0.0
    assert b.p.sum() == pytest.approx(1.0)


def test_observation_is_a_bayes_update():
    b = uniform(2, 1)                         # two tiles, 50/50
    cleared = b.observe({(0, 0): 0.8})
    # P(x0 | not seen) = 0.5 * 0.2 / (0.5 * 0.2 + 0.5) = 1/6
    assert b.at((0, 0)) == pytest.approx(1 / 6)
    assert b.at((1, 0)) == pytest.approx(5 / 6)
    assert cleared == pytest.approx(0.4)
    assert b.probability_of_success == pytest.approx(0.4)


def test_repeated_looks_compound_and_never_reach_certainty():
    b = uniform(2, 1)
    for _ in range(3):
        b.observe({(0, 0): 1.0})              # capped at MAX_POD
    assert b.miss[0, 0] == pytest.approx((1 - MAX_POD) ** 3)
    assert b.at((0, 0)) > 0
    assert b.cleared((0, 0))
    assert b.looks[0, 0] == 3


def test_weaker_sensor_clears_less():
    strong, weak = uniform(), uniform()
    strong.observe({(0, 0): detection_probability(100, 1.0)})
    weak.observe({(0, 0): detection_probability(100, 0.35)})   # under dense conifers
    assert strong.at((0, 0)) < weak.at((0, 0))
    assert not weak.cleared((0, 0)) or weak.miss[0, 0] <= MIN_MISS


def test_detection_probability_is_monotonic_and_bounded():
    values = [detection_probability(v) for v in range(0, 101, 10)]
    assert values == sorted(values)
    assert values[0] == 0.0 and values[-1] <= MAX_POD
    assert detection_probability(100, 0.35) < detection_probability(100, 0.6) <= detection_probability(100, 1.0)


def test_boost_multiplies_and_renormalizes():
    b = uniform(2, 1)
    share = b.boost([(0, 0)], 3.0)
    assert share == pytest.approx(0.75)
    assert b.p.sum() == pytest.approx(1.0)
    b.boost([(0, 0)], 1 / 3)                  # less likely undoes it
    assert b.at((0, 0)) == pytest.approx(0.5)


def test_boost_gives_an_impossible_tile_some_weight():
    b = BeliefMap([[1.0, 0.0]])
    b.boost([(1, 0)], 3.0)
    assert b.at((1, 0)) > 0


@pytest.mark.parametrize("value", [0.0, 0.01, 0.1, 0.25])
def test_set_probability_gives_each_tile_exactly_that_share(value):
    b = BeliefMap(np.random.default_rng(0).random((5, 6)) + 0.1)
    b.observe({(1, 1): 0.5})
    tiles = [(0, 0), (1, 0), (2, 0)]
    got = b.set_probability(tiles, value)
    assert got == pytest.approx(value)
    for t in tiles:
        assert b.at(t) == pytest.approx(value)
    assert b.p.sum() == pytest.approx(1.0)


def test_set_probability_too_big_for_the_area_splits_everything_evenly():
    b = uniform()
    got = b.set_probability([(0, 0), (1, 0)], 0.9)
    assert got == pytest.approx(0.5)
    assert b.at((0, 0)) == pytest.approx(0.5) and b.at((3, 2)) == 0.0


def test_exclude_nullifies_and_survives_observations_and_boosts_elsewhere():
    b = uniform()
    b.exclude([(0, 0), (1, 0)])
    assert b.at((0, 0)) == 0.0 and b.at((1, 0)) == 0.0
    assert b.p.sum() == pytest.approx(1.0)
    b.observe({(2, 2): 0.9, (0, 0): 0.5})
    b.boost([(3, 2)], 3.0)
    b.set_probability([(2, 1)], 0.1)
    assert b.at((0, 0)) == 0.0 and b.cleared((0, 0))


def test_include_brings_back_the_previous_belief():
    b = uniform()
    b.boost([(0, 0)], 3.0)
    before = b.at((0, 0))
    b.exclude([(0, 0)])
    b.include([(0, 0)])
    assert b.at((0, 0)) == pytest.approx(before)


def test_everything_excluded_is_all_zero_not_nan():
    b = uniform(2, 1)
    b.exclude([(0, 0), (1, 0)])
    assert not np.isnan(b.p).any() and b.p.sum() == 0.0


def test_copy_is_independent():
    a = uniform()
    c = a.copy()
    c.exclude([(0, 0)])
    c.observe({(1, 1): 0.9})
    assert a.at((0, 0)) == pytest.approx(1 / 12)
    assert a.miss[1, 1] == 1.0


def test_out_of_bounds_tiles_are_ignored():
    b = uniform()
    b.boost([(-1, 0), (99, 99)])
    b.exclude([(10, 10)])
    assert b.p.sum() == pytest.approx(1.0)
