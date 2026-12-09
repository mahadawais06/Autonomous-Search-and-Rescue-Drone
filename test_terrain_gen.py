"""Natural terrain: mountain ranges, rivers that run downhill, lakes, forests."""

import numpy as np
import pytest

import terrain_gen
from terrain_gen import NEIGHBORS

WATER_LEVEL = 0.2


def maps(n=6, size=(50, 40)):
    return [terrain_gen.generate(*size, seed, WATER_LEVEL) for seed in range(n)]


def test_same_seed_same_land():
    a = terrain_gen.generate(50, 40, 7, WATER_LEVEL)
    b = terrain_gen.generate(50, 40, 7, WATER_LEVEL)
    assert a["trails"] == b["trails"]
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "trails")


def test_heights_stay_between_zero_and_one():
    for land in maps():
        assert land["height"].min() >= 0 and land["height"].max() <= 1


def test_lakes_cover_a_sensible_share():
    for land in maps():
        assert 0.02 <= land["lake"].mean() <= 0.15


def test_every_map_has_a_river():
    for land in maps():
        assert land["river"].any()


def test_rivers_run_downhill_to_a_lake_or_off_the_map():
    """From any river tile there's a way along the river, never uphill, to a lake or the map edge."""
    for land in maps():
        h, river, lake = land["height"], land["river"], land["lake"]
        rows, cols = h.shape
        for start in zip(*np.nonzero(river)):
            seen, stack, reached = {start}, [start], False
            while stack and not reached:
                y, x = stack.pop()
                if y in (0, rows - 1) or x in (0, cols - 1):
                    reached = True
                    break
                for dx, dy in NEIGHBORS:
                    p = (y + dy, x + dx)
                    if lake[p]:
                        reached = True
                        break
                    if river[p] and p not in seen and h[p] <= h[y, x]:
                        seen.add(p)
                        stack.append(p)
            assert reached, f"river at {start} doesn't reach a lake or the map edge"


def largest_area(mask):
    """Tiles of the biggest connected patch of True tiles."""
    seen, best = set(), []
    for start in zip(*np.nonzero(mask)):
        if start in seen:
            continue
        group, stack = [], [start]
        seen.add(start)
        while stack:
            y, x = stack.pop()
            group.append((y, x))
            for dx, dy in NEIGHBORS:
                p = (y + dy, x + dx)
                if 0 <= p[0] < mask.shape[0] and 0 <= p[1] < mask.shape[1] and mask[p] and p not in seen:
                    seen.add(p)
                    stack.append(p)
        best = max(best, group, key=len)
    return best


def test_mountains_form_a_range_not_scattered_bumps():
    """Most maps' biggest stretch of high ground is long and narrow (a chain), not round."""
    elongated = 0
    for land in maps(10):
        tiles = largest_area(land["height"] >= 0.7)
        assert len(tiles) > 10
        ys, xs = np.array(tiles).T
        spread = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
        elongated += spread[-1] > 2 * spread[0]         # clearly longer one way than the other
    assert elongated >= 7                               # two ranges can cross into an X now and then


def test_forests_dont_grow_on_water():
    for land in maps():
        assert not (land["forest"] & (land["lake"] | land["river"])).any()
        assert 0.2 <= land["forest"].mean() <= 0.45


@pytest.mark.parametrize("size", [(1, 1), (4, 1), (7, 7), (20, 20), (100, 100)])
def test_any_map_size_works(size):
    land = terrain_gen.generate(*size, 3, WATER_LEVEL)
    assert land["height"].shape == (size[1], size[0])


# --- Trees, fields and trails ---

def test_tree_heights_only_in_forests():
    for land in maps():
        stature = land["stature"]
        assert stature.min() >= 0 and stature.max() <= 1
        assert not stature[~land["forest"]].any()
        assert stature[land["forest"]].std() > 0.05       # some stands taller than others


def test_fields_are_on_dry_land_not_forest_or_water():
    for land in maps():
        field = land["field"]
        assert field.any()
        assert not (field & (land["lake"] | land["river"] | land["forest"] | land["trail"])).any()
        assert land["height"][field].max() < WATER_LEVEL + terrain_gen.FIELD_MAX_RISE * (1 - WATER_LEVEL) + 1e-9


def test_trails_are_connected_walks_that_avoid_lakes_and_high_ground():
    limit = 0.45
    for seed in range(6):
        land = terrain_gen.generate(50, 40, seed, WATER_LEVEL, trail_limit=limit)
        assert land["trails"], "every map gets at least one trail"
        for path in land["trails"]:
            assert path[0][0] in (0, 49) or path[0][1] in (0, 39)      # starts at a trailhead on the edge
            for (x0, y0), (x1, y1) in zip(path, path[1:]):
                assert max(abs(x1 - x0), abs(y1 - y0)) == 1            # one step at a time
            for x, y in path:
                assert land["trail"][y, x]
                assert not land["lake"][y, x]
                assert land["height"][y, x] < limit


def test_bigger_maps_get_more_trails():
    small = terrain_gen.generate(20, 20, 3, WATER_LEVEL)
    big = terrain_gen.generate(100, 100, 3, WATER_LEVEL)
    assert len(big["trails"]) > len(small["trails"]) >= 1
