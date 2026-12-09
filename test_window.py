"""Window layout: a start size the map fits exactly, and no empty bars around the map."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


def test_start_window_fits_the_map_exactly(monkeypatch):
    import pygame
    from game import Game
    from renderer import Renderer
    from config import MAP_WIDTH, MAP_HEIGHT, SIDEBAR_WIDTH
    game = Game(seed=1)
    game.ui_scale = 1.0   # test at 100% screen scaling, so it works on every laptop
    monkeypatch.setattr(pygame.display, "get_desktop_sizes", lambda: [(1920, 1080)])
    size = game.start_size()
    from operator_panel import PANEL_WIDTH
    renderer = Renderer(pygame.Surface(size), MAP_WIDTH, MAP_HEIGHT, SIDEBAR_WIDTH, right_width=PANEL_WIDTH)
    assert renderer.map_rect == renderer.map_area          # no empty space around the map
    renderer.close()
    game.renderer.close()
    pygame.quit()

def test_space_around_the_map_is_filled_not_left_as_bars():
    import pygame
    from renderer import Renderer
    from simulation import Simulation
    pygame.init()
    screen = pygame.display.set_mode((1500, 800))          # wider than the map needs
    renderer = Renderer(screen, 50, 40, 250)
    sim = Simulation(50, 40, seed=1, log=lambda *_: None)
    renderer.update(1 / 60, (0, 0))
    renderer.draw(sim, None, None, True)
    area, map_rect = renderer.map_area, renderer.map_rect
    assert map_rect.left > area.left                       # there is space on both sides
    for x in (area.left + 5, area.right - 5):
        for y in (20, 400, 780):
            assert sum(screen.get_at((x, y))[:3]) > 30     # not the dark background
    renderer.close()
    pygame.quit()
