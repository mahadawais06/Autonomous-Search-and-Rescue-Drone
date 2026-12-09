"""Vegetation types: grassland, brush, deciduous forest and conifers."""

import numpy as np

from target_identifier import (EMPTY, BRUSH, TREE, CONIFER, VEGETATION, vegetation_factor, cover_factor,
                               terrain_name)
from world import TerrainMap


def counts(seed=3, **kw):
    t = TerrainMap(60, 45, seed=seed, **kw)
    codes = np.array(t.terrain)
    return t, {code: int((codes == code).sum()) for code in (EMPTY, BRUSH, TREE, CONIFER)}


def test_every_vegetation_type_appears():
    found = {BRUSH: 0, TREE: 0, CONIFER: 0}
    for seed in range(4):
        _, c = counts(seed)
        for k in found:
            found[k] += c[k]
    assert all(v > 0 for v in found.values()), found


def test_heights_match_each_type():
    t, _ = counts()
    for y in range(t.height):
        for x in range(t.width):
            code = t.terrain[y][x]
            h = t.vegetation_height(x, y)
            if code in (BRUSH, TREE, CONIFER):
                low, high = VEGETATION[code]["height"]
                assert low <= h <= high, (code, h)
            elif code == EMPTY:
                assert h == 0


def test_denser_vegetation_hides_more():
    assert cover_factor(EMPTY) > cover_factor(BRUSH) > cover_factor(TREE) > cover_factor(CONIFER)
    assert vegetation_factor(EMPTY) >= vegetation_factor(BRUSH) > vegetation_factor(CONIFER)


def test_names_for_the_operator():
    names = {terrain_name(code).lower() for code in (EMPTY, BRUSH, TREE, CONIFER)}
    assert len(names) == 4
    assert any("conifer" in n for n in names)


def test_forest_cover_option_grows_more_trees():
    _, plains = counts(cover="PLAINS")
    _, forest = counts(cover="FOREST")
    assert forest[TREE] + forest[CONIFER] > plains[TREE] + plains[CONIFER]
