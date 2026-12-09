"""Zooming and moving the map (Google Maps style), and choosing the map size before a mission."""

import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


@pytest.fixture
def renderer():
    import pygame
    from renderer import Renderer
    pygame.init()
    r = Renderer(pygame.display.set_mode((1250, 800)), 50, 40, 250)
    yield r
    r.close()
    pygame.quit()


def settle(r, seconds=1.0):
    for _ in range(round(seconds * 60)):
        r.update(1 / 60, (0, 0))


def test_zoom_glides_to_its_new_level(renderer):
    renderer.zoom_by(2.0)
    renderer.update(1 / 60, (0, 0))
    assert 1.0 < renderer.zoom < 2.0                         # on its way, not a jump
    settle(renderer)
    assert renderer.zoom == 2.0
    assert renderer.tile_w == pytest.approx(renderer.base_tile * 2)


def test_zooming_keeps_the_point_under_the_mouse_still(renderer):
    mouse = (900, 300)
    tile_before = renderer.screen_to_tile(mouse)
    renderer.zoom_by(2.5, mouse)
    for _ in range(90):
        renderer.update(1 / 60, mouse)
    assert renderer.screen_to_tile(mouse) == tile_before


def test_zoom_stays_between_fit_and_the_closest_level(renderer):
    from renderer import MAX_ZOOM
    renderer.zoom_by(0.5)
    settle(renderer)
    assert renderer.zoom == 1.0
    for _ in range(10):
        renderer.zoom_by(2.0)
    settle(renderer)
    assert renderer.zoom == MAX_ZOOM


def test_dragging_moves_the_map_but_never_past_its_edges(renderer):
    renderer.zoom_by(2.0)
    settle(renderer)
    before = renderer.screen_to_tile(renderer.map_area.center)
    renderer.pan_by(-200, 0)                                 # drag left: see more of the east
    after = renderer.screen_to_tile(renderer.map_area.center)
    assert after[0] > before[0]
    renderer.pan_by(-100000, -100000)                        # far past the corner
    assert renderer.view_rect == renderer.map_area           # the map still fills the view
    assert renderer.screen_to_tile((renderer.map_area.right - 1, renderer.map_area.bottom - 1)) == (49, 39)


def test_tiles_and_clicks_line_up_at_any_zoom(renderer):
    renderer.zoom_by(2.7, (800, 400))
    settle(renderer)
    for x in range(50):
        for y in range(40):
            cx, cy = renderer.tile_center((x, y))
            if renderer.view_rect.collidepoint(cx, cy):
                assert renderer.screen_to_tile((cx, cy)) == (x, y)
    a, b = renderer.tile_rect((10, 10)), renderer.tile_rect((11, 10))
    assert a.right == b.left                                 # neighbours share an edge: no gaps


def test_the_zoomed_map_doesnt_take_clicks_under_the_panel(renderer):
    renderer.zoom_by(3.0)
    settle(renderer)
    assert renderer.screen_to_tile((100, 400)) is None       # over the panel

def test_the_map_edge_isnt_drawn_over_the_panel(renderer):
    from simulation import Simulation
    sim = Simulation(50, 40, seed=2, log=lambda *_: None)
    renderer.update(1 / 60, (0, 0))
    renderer.draw(sim, None, None, True)
    panel = renderer.panel.rect
    before = [tuple(renderer.screen.get_at((x, 300))) for x in range(panel.right)]
    renderer.zoom_by(3.0, (1100, 400))                       # zoom toward the right: the map's left edge goes under the panel
    settle(renderer)
    renderer.draw(sim, None, None, True)
    assert renderer.map_rect.left < panel.right
    after = [tuple(renderer.screen.get_at((x, 300))) for x in range(panel.right)]
    assert after == before                                   # the panel looks exactly the same

def test_zoom_buttons(renderer):
    assert renderer.zoom_button_at(renderer.zoom_in_rect.center) == 1
    assert renderer.zoom_button_at(renderer.zoom_out_rect.center) == -1
    assert renderer.zoom_button_at(renderer.map_area.center) is None
    assert renderer.map_area.contains(renderer.zoom_in_rect.union(renderer.zoom_out_rect))


def test_zoomed_frames_draw(renderer):
    from simulation import Simulation
    sim = Simulation(50, 40, seed=2, log=lambda *_: None)
    sim.post_lkp_setup((25, 20))
    renderer.views["searched"] = True
    for zoom in (1.0, 2.0, 4.0):
        renderer.zoom_by(zoom / renderer.target_zoom)
        settle(renderer, 0.5)
        sim.update(1 / 30)
        renderer.draw(sim, None, None)


def test_new_map_size_lays_out_again(renderer):
    renderer.zoom_by(2.0)
    settle(renderer)
    renderer.set_map_size(100, 100)
    assert renderer.zoom == 1.0
    assert renderer.screen_to_tile(renderer.tile_center((99, 99))) == (99, 99)
    assert renderer.map_area.contains(renderer.map_rect)


# --- The game: clicks versus drags, and the map size ---

@pytest.fixture
def game():
    import pygame
    from game import Game
    g = Game(seed=1)
    yield g
    g.renderer.close()
    pygame.quit()


def test_a_click_is_a_click_and_a_drag_moves_the_map(game):
    import pygame
    r = game.renderer
    r.zoom_by(2.0)
    settle(r)
    p = r.map_area.center
    E = pygame.event.Event
    assert game.handle_map_mouse(E(pygame.MOUSEBUTTONDOWN, button=1, pos=p)) == "handled"
    assert game.handle_map_mouse(E(pygame.MOUSEBUTTONUP, button=1, pos=p)) == ("click", p)

    center = r.center
    game.handle_map_mouse(E(pygame.MOUSEBUTTONDOWN, button=1, pos=p))
    game.handle_map_mouse(E(pygame.MOUSEMOTION, pos=(p[0] + 40, p[1]), rel=(40, 0), buttons=(1, 0, 0)))
    assert game.handle_map_mouse(E(pygame.MOUSEBUTTONUP, button=1, pos=(p[0] + 40, p[1]))) == "handled"
    assert r.center[0] < center[0]                           # dragged right: the view moved west


def test_choosing_a_map_size_makes_a_map_of_that_size(game):
    panel = game.renderer.panel
    panel.map_size = (60, 45)
    game._sync_setup()
    game.apply_map_size(force=True)
    assert (game.sim.terrain.width, game.sim.terrain.height) == (60, 45)
    assert (game.renderer.map_width, game.renderer.map_height) == (60, 45)


def test_choosing_a_landscape_makes_a_new_map_with_it(game):
    panel = game.renderer.panel
    panel.landscape = {"cover": "FOREST", "fields": False, "trails": False}
    game._sync_setup()
    game.apply_map_size(force=True)
    terrain = game.sim.terrain
    assert terrain.cover == "FOREST" and not terrain.fields and not terrain.trails_on
    assert terrain.trails == []


@pytest.mark.parametrize("size", [(20, 20), (100, 100)])
def test_smallest_and_largest_maps_run_a_mission(size):
    from simulation import Simulation
    sim = Simulation(*size, seed=4, log=lambda *_: None)
    sim.post_lkp_setup((size[0] // 2, size[1] // 2))
    for _ in range(300):
        sim.update(1 / 30)
    assert sim.mission.percent_searched > 0
