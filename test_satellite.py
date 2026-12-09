import os

import numpy as np
import pytest

import satellite
from target_identifier import EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP, WATER, SAND
from world import TerrainMap

TILE = satellite.REFERENCE_TILE_PX   # the size the look is tuned at


def bake_tiles(codes, elevation=None, moisture=None, seed=0):
    rows, cols = len(codes), len(codes[0])
    elevation = elevation or [[20] * cols for _ in range(rows)]
    moisture = moisture or [[0.5] * cols for _ in range(rows)]
    return satellite.bake(codes, elevation, moisture, TILE, TILE, seed=seed)


def tile_color(image, x, y):
    """Average color of one tile (single pixels vary with texture, tree crowns, and gaps)."""
    return image[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE].reshape(-1, 3).mean(axis=0)


# --- Satellite picture ---

def test_bake_size_and_type():
    image = bake_tiles([[EMPTY] * 5 for _ in range(4)])
    assert image.shape == (4 * TILE, 5 * TILE, 3)
    assert image.dtype == np.uint8


def test_same_seed_same_picture():
    codes = [[EMPTY, TREE, WATER], [SAND, MOUNTAIN, EMPTY]]
    assert np.array_equal(bake_tiles(codes, seed=3), bake_tiles(codes, seed=3))


def test_each_tile_shows_its_own_terrain():
    # One 3x3 block per terrain type, so each block's center is far from other types.
    types = [WATER, SAND, EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP]
    codes = [[types[x // 3] for x in range(18)] for _ in range(3)]
    # Heights in each type's usual band (a sheer cliff would be covered in contour lines).
    band = {WATER: -30, SAND: -15, EMPTY: 10, TREE: 10, MOUNTAIN: 45, MOUNTAIN_TOP: 65}
    elevation = [[band[types[x // 3]] for x in range(18)] for _ in range(3)]
    image = bake_tiles(codes, elevation)
    water, sand, grass, forest, rock, snow = (tile_color(image, 3 * i + 1, 1) for i in range(6))
    greenness = lambda c: c[1] / c[0]

    assert water[2] > water[0]                                # blue
    assert sand[0] > sand[2] and sand.sum() > grass.sum()     # warm and light
    assert greenness(grass) > greenness(sand)                 # greener than sand
    assert greenness(forest) > greenness(rock)                # forest is green...
    assert forest.sum() < grass.sum() < sand.sum()            # ...and the darkest land
    assert abs(rock[0] - rock[2]) < 40                        # grey
    assert snow.min() > 180 and snow.max() < 255              # near white, not blown out
    assert snow.sum() > max(c.sum() for c in (water, sand, grass, forest, rock))   # the brightest


def test_hillshade_lights_slopes_facing_the_north_west_sun():
    ramp = np.tile(np.arange(20, dtype=float), (20, 1))      # rises toward the east, so faces west
    assert satellite.hillshade(ramp)[10, 10] > 1             # facing the sun
    assert satellite.hillshade(-ramp)[10, 10] < 1            # facing away from it
    assert satellite.hillshade(np.zeros((5, 5)))[2, 2] == pytest.approx(1)


def test_contours_follow_elevation_levels():
    height = np.tile(np.linspace(0, 9, 10), (3, 1)) + 5      # crosses the 10 level at column 5
    alpha = satellite.contour_alpha(height)
    assert alpha[1, 5] > satellite.CONTOUR_ALPHA * 0.8       # on the line
    assert alpha[1, 0] == 0                                  # far from any line


def test_flat_ground_on_a_contour_level_has_no_line():
    assert satellite.contour_alpha(np.full((5, 5), 20.0)).max() == 0


def test_index_contour_lines_are_stronger():
    on_index = satellite.contour_alpha(np.tile(np.linspace(-5, 5, 11), (3, 1)))[1, 5]   # level 0
    on_plain = satellite.contour_alpha(np.tile(np.linspace(5, 15, 11), (3, 1)))[1, 5]   # level 10
    assert on_index > on_plain


def test_bake_full_map_is_fast_enough():
    import time
    terrain = TerrainMap(50, 40, seed=1)
    start = time.perf_counter()
    satellite.bake(terrain.terrain, terrain.elevation, terrain.moisture, 16, 16)
    assert time.perf_counter() - start < 2.0   # done once per map, never per frame


# --- Terrain data used by the picture ---

def test_moisture_is_between_zero_and_one():
    terrain = TerrainMap(20, 16, seed=2)
    values = [v for row in terrain.moisture for v in row]
    assert len(terrain.moisture) == 16 and len(terrain.moisture[0]) == 20
    assert 0 <= min(values) and max(values) <= 1


def test_version_changes_only_when_terrain_changes():
    terrain = TerrainMap(10, 8, seed=0)
    terrain.terrain[0][0] = TREE
    version = terrain.version
    terrain.clear((0, 0))
    assert terrain.version == version + 1
    terrain.clear((0, 0))                    # already empty: nothing to redraw
    assert terrain.version == version + 1
    terrain.randomize()
    assert terrain.version == version + 2


# --- Renderer (headless) ---

@pytest.fixture
def renderer():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from renderer import Renderer
    pygame.init()
    screen = pygame.display.set_mode((1050, 800))
    yield Renderer(screen, 50, 40, 250)
    pygame.quit()


def test_clicks_map_to_the_tile_drawn_there(renderer):
    for tile in [(0, 0), (49, 39), (17, 23)]:
        assert renderer.screen_to_tile(renderer.tile_center(tile)) == tile
    assert renderer.screen_to_tile((10, 10)) is None          # sidebar


def test_map_picture_is_made_once_per_map(renderer):
    terrain = TerrainMap(50, 40, seed=0)
    first = renderer._get_backdrop(terrain)
    assert renderer._get_backdrop(terrain) is first          # reused, not painted again
    terrain.randomize()
    assert renderer._get_backdrop(terrain) is not first      # new map, new picture


def test_contour_lines_are_off_at_start_and_toggle(renderer):
    assert not renderer.views["contours"]     # every layer starts off
    renderer.toggle_view("contours")
    assert renderer.views["contours"]


def test_clicking_a_layer_row_names_that_layer(renderer):
    for name, rect in renderer.panel.layer_rects.items():
        assert renderer.view_at(rect.center) == name
    assert renderer.view_at(renderer.tile_center((10, 10))) is None   # on the map


def panel_controls(panel):
    return [panel.pause_rect, panel.reset_rect, panel.debug_rect, *panel.layer_rects.values()]


def test_panel_controls_fit_in_the_sidebar_without_overlapping(renderer):
    panel = renderer.panel
    rects = panel_controls(panel)
    for i, rect in enumerate(rects):
        assert panel.rect.contains(rect)
        assert not any(rect.colliderect(other) for other in rects[i + 1:])
    assert max(r.bottom for r in rects) < panel.shortcuts_top


def test_resizing_relays_out_the_map_and_clicks(renderer):
    import pygame
    small_tile = renderer.tile_w
    renderer.resize(pygame.display.set_mode((1600, 1000)))
    assert renderer.tile_w > small_tile                       # bigger window, bigger and sharper tiles
    assert renderer.map_rect.left >= renderer.panel.rect.right
    for tile in [(0, 0), (49, 39), (17, 23)]:
        assert renderer.screen_to_tile(renderer.tile_center(tile)) == tile


def test_panel_scales_with_screen_dpi_and_fits_small_windows():
    import pygame
    from sidebar import Sidebar, MIN_HEIGHT
    pygame.init()
    normal, scaled = Sidebar(280, 800, 1.0), Sidebar(350, 1000, 1.25)
    assert scaled.pause_rect.height == round(normal.pause_rect.height * 1.25)
    small = Sidebar(280, MIN_HEIGHT, 1.0)                     # smallest window allowed
    assert not small.show_shortcuts                           # hidden rather than overlapping
    assert all(small.rect.contains(r) for r in panel_controls(small))
    assert Sidebar(280, 800, 1.0).show_shortcuts

# --- Fields, grass and trails ---

def test_fields_are_earth_colored_and_grass_is_green():
    from target_identifier import FIELD
    codes = [[EMPTY] * 3 + [FIELD] * 3 for _ in range(3)]
    image = bake_tiles(codes)
    grass, field = tile_color(image, 1, 1), tile_color(image, 4, 1)
    assert grass[1] > grass[0] and grass[1] > grass[2]          # green
    assert field[0] > field[1] > field[2]                       # brown / beige: red over green over blue


def test_a_trail_shows_as_a_light_path_through_a_forest():
    from target_identifier import TRAIL
    codes = [[TREE] * 7 for _ in range(7)]
    for x in range(7):
        codes[3][x] = TRAIL
    plain = bake_tiles([[TREE] * 7 for _ in range(7)])
    path = satellite.bake(codes, [[20] * 7 for _ in range(7)], [[0.5] * 7 for _ in range(7)],
                          TILE, TILE, seed=0, trails=[[(x, 3) for x in range(7)]])
    row = slice(3 * TILE + TILE // 2 - 1, 3 * TILE + TILE // 2 + 2)
    assert path[row].mean() > plain[row].mean() + 15            # beige dirt instead of dark canopy
    assert satellite.tile_cover(np.array(codes))[3, 3] == satellite.FOREST_C   # woods either side


def test_taller_trees_have_wider_crowns():
    rng = lambda: np.random.default_rng(1)
    density = np.full((60, 60), 0.5, dtype=np.float32)
    short = satellite.crown_heights(density, rng(), size=np.zeros((60, 60)))
    tall = satellite.crown_heights(density, rng(), size=np.ones((60, 60)))
    assert (tall > 0).mean() > (short > 0).mean()


# --- Sharper picture, zigzag trails ---

def test_a_trail_zigzags_where_it_swings_and_runs_straight_where_it_doesnt():
    path = [(x, 3) for x in range(8)]
    nudge = np.zeros((7, 8, 2))
    straight = satellite.trail_points(path, nudge, np.zeros((7, 8)), 7, 8)
    zigzag = satellite.trail_points(path, nudge, np.ones((7, 8)), 7, 8)
    assert np.allclose(straight[:, 1], 3.5)                         # no sideways swing at all
    sides = np.sign(zigzag[1:-1, 1] - 3.5)
    assert (sides[1:] == -sides[:-1]).all()                         # left, right, left, ...
    assert np.abs(zigzag[1:-1, 1] - 3.5).min() > 0.3


def test_trails_sharing_tiles_share_one_path_either_way():
    path = [(1, 1), (2, 2), (3, 3), (4, 3), (5, 3)]
    nudge = np.random.default_rng(0).uniform(-0.1, 0.1, (6, 6, 2))
    swing = np.ones((6, 6))
    there = satellite.trail_points(path, nudge, swing, 6, 6)
    back = satellite.trail_points(path[::-1], nudge, swing, 6, 6)[::-1]
    assert np.allclose(there, back)


def test_sharpening_crisps_up_edges():
    codes = [[TREE] * 4 + [EMPTY] * 4 for _ in range(6)]
    sharp = bake_tiles(codes).astype(float)
    old = satellite.SHARPEN
    satellite.SHARPEN = 0
    try:
        soft = bake_tiles(codes).astype(float)
    finally:
        satellite.SHARPEN = old
    edges = lambda img: np.abs(np.diff(img.mean(axis=2), axis=1)).mean()
    assert edges(sharp) > edges(soft) * 1.2
