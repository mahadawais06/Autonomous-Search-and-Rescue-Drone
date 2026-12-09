"""Headless smoke tests: operator panel, dashboard, view styles and map tools in game.py."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

import minimap
from dashboard import Dashboard
from operator_panel import OperatorPanel, PANEL_WIDTH
from sidebar import Sidebar
from sim_config import Scenario, SimConfig
from sim_manager import SimulationManager, VIEW_STYLES


@pytest.fixture
def screen():
    pygame.init()
    surface = pygame.display.set_mode((1400, 860))
    yield surface
    pygame.quit()


def ready(manager, seed=7):
    return manager.create(Scenario(seed=seed, width=40, height=30, lkp=(20, 15)))


@pytest.mark.parametrize("style", list(VIEW_STYLES))
def test_every_style_makes_a_picture(style):
    m = SimulationManager()
    e = ready(m)
    e.sim.exclude_area(e.sim.tool_tiles((3, 3), 1))
    rgb = minimap.style_rgb(e.sim, style)
    assert rgb.shape == (30, 40, 3) and rgb.dtype == np.uint8
    if style == "obstacles":
        e.sim.set_max_altitude(200)
        assert (minimap.style_rgb(e.sim, style) == minimap.BLOCKED).all(axis=2).sum() == \
            e.sim.terrain.blocked_mask().sum() - (e.sim.terrain.blocked_mask() & e.sim.belief.excluded).sum()


def test_operator_panel_clicks_become_actions(screen):
    panel = OperatorPanel(PANEL_WIDTH, 860, 1100)
    assert panel.handle_click((10, 10), setup=False) is None            # not on the panel
    assert panel.handle_click(panel.dashboard_rect.center, False) == ("dashboard",)
    assert panel.handle_click(panel.steppers[("altitude", -1)].center, False) == ("altitude", -1)
    assert panel.handle_click(panel.strategy_rects["spiral"].center, False) == ("strategy", "spiral")
    assert panel.handle_click(panel.style_rects["heatmap"].center, False) == ("style", "heatmap")
    assert panel.handle_click(panel.tool_rects["exclude"].center, False) == ("tool", "exclude")
    assert panel.tool == "exclude"
    assert panel.handle_click(panel.launch_pick_rect.center, True) == ("launch_pick", True)
    assert panel.picking_launch
    panel.tool_key("]")
    assert panel.brush == 2


def test_operator_panel_draws_with_a_live_dialogue(screen):
    m = SimulationManager()
    e = ready(m)
    m.set_paused(e, False)
    m.step(5)
    panel = OperatorPanel(PANEL_WIDTH, 860, 1100)
    panel.draw(screen, {"name": e.name, "setup": False, "started": True, "config": e.sim.config,
                        "launch": "x", "style": "terrain", "hover": ["a", "b"], "dialogue": e.sim.dialogue}, (0, 0))


def test_pause_button_label_distinguishes_play_from_unpause(screen):
    panel = Sidebar(280, 860)

    def draw(paused, ready_to_start):
        panel._text_cache.clear()
        status = ("Mission", "Position: 0, 0", "Searched: 0%", "Speed: 0", "Altitude: 0",
                  "Battery: 100%")
        panel.draw(screen, status, 60, paused, False, {}, (0, 0), False, ready_to_start=ready_to_start)
        return {text for text, _, _ in panel._text_cache}

    assert "Play" in draw(paused=True, ready_to_start=True)
    assert "Pause" in draw(paused=False, ready_to_start=False)
    assert "Resume" in draw(paused=True, ready_to_start=False)


def test_dashboard_draws_cards_and_table_and_its_buttons_work(screen):
    m = SimulationManager()
    a = ready(m)
    m.experiment(a, "strategy")
    board = Dashboard()
    board.draw(screen, m, a, (0, 0))
    actions = [action for _, action in board._buttons]
    kinds = {action[0] for action in actions}
    assert {
        "new", "run_all", "remove_all", "pause_all", "fast", "compare", "export", "open", "clone", "reset"
    } <= kinds
    open_rect = next(rect for rect, action in board._buttons if action[0] == "open" and action[1] is a)
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=open_rect.center)
    assert board.handle_event(click) == ("open", a)
    remove_all_rect = next(rect for rect, action in board._buttons if action[0] == "remove_all")
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=remove_all_rect.center)
    assert board.handle_event(click) == ("remove_all",)
    board.compare = True
    board.draw(screen, m, a, (0, 0))


def test_game_tools_change_the_belief_and_dashboard_round_trip(screen):
    from game import Game
    g = Game(seed=3)
    try:
        g.start_mission((25, 20))
        assert g.mode == "sim" and not g.entry.paused and not g.sim.paused and g.sim.elapsed == 0
        g.manager.step(0.1)
        assert g.sim.elapsed > 0 and g.sim.started
        g.toggle_pause()
        assert g.entry.paused and g.sim.paused
        g.renderer.panel._text_cache.clear()
        g.draw()
        rendered_text = {text for text, _, _ in g.renderer.panel._text_cache}
        assert "Click play to start the mission" not in rendered_text
        assert "Resume" in rendered_text
        g.renderer.operator.tool = "exclude"
        g.use_tool((5, 5), corner=(8, 8))
        assert g.sim.belief.excluded[5:9, 5:9].all()
        g.use_tool((5, 5), alt=True)                   # Alt/Option: put it back
        assert not g.sim.belief.excluded[5, 5]
        g.renderer.operator.tool = "boost"
        before = g.sim.belief.at((30, 30)) if g.sim.terrain.in_bounds((30, 30)) else None
        g.use_tool((30, 30))
        if before is not None:
            assert g.sim.belief.at((30, 30)) > before
        g.operator_action(("altitude", -1))
        assert g.sim.config.max_altitude in (375.0, 400.0)
        g.operator_action(("dashboard",))
        assert g.mode == "dashboard"
        g.draw()
        g.dashboard_action(("clone", g.entry))
        assert len(g.manager.entries) == 2
        g.dashboard_action(("open", g.manager.entries[1]))
        assert g.sim is g.manager.entries[1].sim and g.mode == "sim"
        g.operator_action(("dashboard",))
        g.dashboard.fast_forward = True
        g.dashboard_action(("remove_all",))
        assert not g.manager.entries and g.entry is None and g.sim is None
        assert g.dashboard.selected is None and not g.dashboard.fast_forward
        g.draw()
        assert all(action[0] != "remove_all" for _, action in g.dashboard._buttons)
        g.dashboard_action(("new",))
        assert len(g.manager.entries) == 1 and g.entry is g.manager.entries[0]
        g.operator_action(("dashboard",))
        g.draw()
        g.dashboard.fast_forward = True
        g.dashboard_action(("remove", g.entry))
        assert not g.manager.entries and g.entry is None and g.sim is None
        assert g.dashboard.selected is None and not g.dashboard.fast_forward
        assert g.mode == "dashboard"
        g.draw()
    finally:
        g.renderer.close()
