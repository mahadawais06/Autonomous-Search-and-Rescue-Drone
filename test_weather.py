"""Weather: rain, fog and night drawn over the map, chosen on the setup screen, and how they change the search."""

import numpy as np
import pytest

from mission import Mission
from target_identifier import (EMPTY, TREE, WEATHER_EFFECTS, get_visibility, weather_effects,
                               IDENTIFY_THRESHOLD, DETECT_THRESHOLD)
from weather import WEATHERS, next_weather, tileable_noise


# --- Choosing the weather ---

def test_w_cycles_through_every_weather():
    seen = ["CLEAR"]
    for _ in range(4):
        seen.append(next_weather(seen[-1]))
    assert seen == ["CLEAR", "RAIN", "FOG", "NIGHT", "CLEAR"]
    assert next_weather("SOMETHING ELSE") == "CLEAR"


def test_setup_panel_has_weather_buttons():
    from tests.test_person_types import make_panel
    panel = make_panel()
    assert panel.weather == "CLEAR"
    assert panel.handle_setup_click(panel.weather_rects["FOG"].center)
    assert panel.weather == "FOG"
    for rect in panel.weather_rects.values():
        assert panel.landscape_area.contains(rect)              # fits where the map layers go


def test_changing_the_weather_keeps_the_map():
    from simulation import Simulation
    sim = Simulation(30, 30, seed=2, log=lambda *_: None)
    before = [row[:] for row in sim.terrain.terrain]
    sim.set_weather("NIGHT")
    assert sim.weather == "NIGHT" and sim.terrain.terrain == before


# --- What the drone can see ---

def test_every_weather_has_effects_and_clear_changes_nothing():
    assert set(WEATHER_EFFECTS) == set(WEATHERS)
    assert weather_effects("CLEAR") == (5, 1.0)
    for weather in ("RAIN", "FOG", "NIGHT"):
        depth, clarity = weather_effects(weather)
        assert depth <= 5 and clarity < 1


def test_bad_weather_makes_people_under_trees_harder_to_make_out():
    grid = [[EMPTY] * 7 for _ in range(7)]
    grid[2][3] = TREE                                           # one tree between the drone and (3, 1)
    clear = get_visibility(grid, (3, 3), (3, 1), "N")
    rainy = get_visibility(grid, (3, 3), (3, 1), "N", clarity=weather_effects("RAIN")[1])
    assert rainy < clear
    night = get_visibility(grid, (3, 3), (3, 1), "N", clarity=weather_effects("NIGHT")[1])
    assert DETECT_THRESHOLD <= night < IDENTIFY_THRESHOLD       # spotted, but it has to fly over to check


def test_open_ground_is_still_identified_in_any_weather():
    grid = [[EMPTY] * 7 for _ in range(7)]
    for weather in WEATHERS:
        assert get_visibility(grid, (3, 3), (3, 1), "N", clarity=weather_effects(weather)[1]) >= IDENTIFY_THRESHOLD


def test_fog_shortens_the_camera_cone():
    grid = [[EMPTY] * 15 for _ in range(15)]
    clear, fog = Mission(grid, {}), Mission(grid, {}, weather="FOG")
    clear.look((7, 2))
    fog.look((7, 2))
    assert len(fog.last_fov) < len(clear.last_fov)
    assert max(y for _, y in fog.last_fov) - 2 <= weather_effects("FOG")[0]


def test_weather_can_change_mid_mission():
    grid = [[EMPTY] * 15 for _ in range(15)]
    mission = Mission(grid, {})
    mission.set_weather("NIGHT")
    assert (mission.view_depth, mission.clarity) == weather_effects("NIGHT")


def test_a_person_right_below_is_always_found():
    grid = [[TREE] * 5 for _ in range(5)]
    for weather in WEATHERS:
        mission = Mission(grid, {(2, 2): "PERSON"}, weather=weather)
        assert mission.look((2, 2)) == ("found", (2, 2))


# --- Drawing ---

def test_fog_pattern_repeats_without_a_seam():
    noise = tileable_noise(64, (2, 4, 8), np.random.default_rng(0))
    assert noise.min() >= 0 and noise.max() <= 1
    # The last row and column lead smoothly back into the first.
    assert np.abs(noise[0] - noise[-1]).max() < 0.1
    assert np.abs(noise[:, 0] - noise[:, -1]).max() < 0.1


@pytest.mark.parametrize("weather", WEATHERS)
def test_each_weather_draws_and_changes_the_map(weather):
    import pygame
    from renderer import Renderer
    from simulation import Simulation
    pygame.init()
    screen = pygame.display.set_mode((1000, 700))
    r = Renderer(screen, 30, 24, 250)
    sim = Simulation(30, 24, seed=4, log=lambda *_: None)
    sim.post_lkp_setup((15, 12))
    try:
        sim.set_weather("CLEAR")
        for _ in range(3):
            r.update(1 / 60, (0, 0))
            r.draw(sim, None, None)
        clear = pygame.surfarray.array3d(screen.subsurface(r.view_rect)).astype(int)
        sim.set_weather(weather)
        for _ in range(3):
            sim.update(1 / 60)
            r.update(1 / 60, (0, 0))
            r.draw(sim, None, None)
        now = pygame.surfarray.array3d(screen.subsurface(r.view_rect)).astype(int)
        changed = np.abs(now - clear).mean()
        if weather == "CLEAR":
            assert changed < 3                                  # only the drone moved a little
        else:
            assert changed > 5
        if weather == "NIGHT":
            assert now.mean() < clear.mean() * 0.6              # dark
        if weather == "FOG":
            assert now.mean() > clear.mean()                    # pale
    finally:
        r.close()
        pygame.quit()


def test_fog_stays_fixed_to_the_map_when_panning():
    import pygame
    from weather import WeatherLayer
    pygame.init()

    class View:                                   # just what the fog needs from the renderer
        def __init__(self, offset_x):
            self.view_rect = pygame.Rect(0, 0, 240, 120)
            self.tile_w = self.tile_h = 12.0
            self.map_x_offset, self.map_y_offset = offset_x, 0.0
            self.zoom, self.ui_scale = 1.0, 1.0

    def fog(offset_x):
        layer = WeatherLayer()
        layer._t = 5.0
        surface = pygame.Surface((240, 120), pygame.SRCALPHA)
        layer._draw_fog(surface, View(offset_x), surface.get_rect())
        return pygame.surfarray.array_alpha(surface).astype(int)

    still, panned = fog(0.0), fog(-36.0)         # the map dragged 3 tiles to the left
    # Away from the edges, the fog moved with the map: no jumping or swimming.
    moved = np.abs(panned[20:180, 10:110] - still[56:216, 10:110])
    assert moved.mean() < 2 and moved.max() <= 12                  # out of 255: only smoothing differences


def test_fog_thins_out_zoomed_in():
    import pygame
    from weather import FOG_ZOOMED_IN, zoom_share

    class Zoomed:
        zoom = 3.0
    assert zoom_share(Zoomed()) == 1.0
    assert FOG_ZOOMED_IN < 0.5


def test_night_light_follows_the_drawn_cone_with_soft_edges():
    import pygame
    from renderer import Renderer
    from simulation import Simulation
    from weather import NIGHT_DARK
    pygame.init()
    screen = pygame.display.set_mode((1000, 700))
    r = Renderer(screen, 30, 24, 250)
    sim = Simulation(30, 24, seed=4, log=lambda *_: None)
    sim.post_lkp_setup((15, 12))
    sim.set_weather("NIGHT")
    try:
        for _ in range(5):
            sim.update(1 / 60)
            r.update(1 / 60, (0, 0))
            r.draw(sim, None, None)
        assert r.cone_view is not None                           # the smooth cone the map shades
        light, _ = r.weather_layer._cone_light(r)
        alpha = pygame.surfarray.array_alpha(light)
        assert alpha.min() < NIGHT_DARK[3] / 2                   # well lit in the cone
        assert alpha.max() == NIGHT_DARK[3]                      # dark around it
        assert len(np.unique(alpha)) > 30                        # a soft edge, not square tiles
    finally:
        r.close()
        pygame.quit()


def test_no_weather_until_the_map_shows():
    import pygame
    from renderer import Renderer
    from simulation import Simulation
    pygame.init()
    screen = pygame.display.set_mode((1000, 700))
    r = Renderer(screen, 30, 24, 250)
    sim = Simulation(30, 24, seed=4, log=lambda *_: None)
    sim.set_weather("NIGHT")
    try:
        r._paint_satellite = lambda *_: False                    # the map picture isn't painted yet
        r.draw(sim, None, None, lkp=True)                        # so "Loading map…" shows
        assert not r.map_shown
        loading = pygame.surfarray.array3d(screen.subsurface(r.view_rect)).astype(int)
        assert loading.mean() > 20                               # not darkened by night
    finally:
        r.close()
        pygame.quit()



def test_at_night_the_light_replaces_the_blue_cone(monkeypatch):
    import pygame
    import renderer
    from renderer import Renderer
    from simulation import Simulation
    pygame.init()
    screen = pygame.display.set_mode((1000, 700))
    r = Renderer(screen, 30, 24, 250)
    sim = Simulation(30, 24, seed=4, log=lambda *_: None)
    sim.post_lkp_setup((15, 12))
    monkeypatch.setattr(renderer, "FOV_COLOR", (255, 0, 0, 255))     # a solid red cone, easy to spot
    try:
        def brightest_cone_spot(weather):
            sim.set_weather(weather)
            for _ in range(20):
                r.update(1 / 60, (0, 0))
                r.draw(sim, None, None)
            block, corner, size = r.cone_view                   # still worked out at night, for the light
            rows, cols = np.mgrid[0:block.shape[0], 0:block.shape[1]]
            xs = corner[0] + (cols + 0.5) / block.shape[1] * size[0]
            ys = corner[1] + (rows + 0.5) / block.shape[0] * size[1]
            drone_x, drone_y = r.tile_center(sim.drone_draw_pos())
            # A well-lit point a few tiles out, clear of the drone's picture.
            away = np.hypot(xs - drone_x, ys - drone_y) * (block > 0.4 * block.max())
            row, col = np.unravel_index(np.argmax(away), block.shape)
            x, y = round(xs[row, col]), round(ys[row, col])
            spot = pygame.surfarray.array3d(screen)[x - 2:x + 3, y - 2:y + 3].astype(int)
            return (spot[..., 0] - spot[..., 1]).mean()        # how much redder than green
        shaded, lit = brightest_cone_spot("CLEAR"), brightest_cone_spot("NIGHT")
        assert shaded > 80 and lit < shaded - 60                 # no shaded cone at night: the light is the cone
    finally:
        r.close()
        pygame.quit()


def test_weather_picker_thumb_slides_to_the_choice():
    import pygame
    from tests.test_person_types import make_panel
    panel = make_panel()
    surface = pygame.Surface(panel.rect.size)
    panel._draw_landscape(surface)                            # thumb starts on Clear
    start, end = panel.weather_rects["CLEAR"].x, panel.weather_rects["NIGHT"].x
    assert panel._weather_thumb_x == start
    panel.weather = "NIGHT"
    panel._weather_clock = pygame.time.get_ticks() / 1000 - 0.03
    panel._draw_landscape(surface)
    assert start < panel._weather_thumb_x < end                # part of the way there
    panel._weather_clock = pygame.time.get_ticks() / 1000 - 0.1
    for _ in range(10):
        panel._weather_clock -= 0.1
        panel._draw_landscape(surface)
    assert panel._weather_thumb_x == end                       # and settles on Night


def test_weather_changes_are_logged():
    from simulation import Simulation
    logs = []
    sim = Simulation(30, 24, seed=4, log=logs.append)
    sim.post_lkp_setup((15, 12))
    assert any(line.startswith("Weather: Clear") for line in logs)
    sim.set_weather("FOG")
    assert logs.count("Weather changed to Fog (the camera sees 3 tiles, at 80% visibility)") == 1
    sim.set_weather("FOG")                                       # no change, nothing logged
    assert sum("Weather changed" in line for line in logs) == 1


def test_mission_summary_records_the_weather():
    from simulation import Simulation
    sim = Simulation(30, 24, seed=4, log=lambda *_: None)
    sim.post_lkp_setup((15, 12))
    sim.set_weather("RAIN")
    sim.end_mission("found", "done")
    assert sim.mission_summary["weather"] == "Rain"


def test_weather_row_fits_in_the_status_area():
    import pygame
    from tests.test_person_types import make_panel
    from target_identifier import weather_reach_text
    panel = make_panel()
    assert weather_reach_text("FOG") == "Sees 3 tiles · 80% clear"
    battery_bottom = panel.detail_rows[7] + panel.px(36)        # the battery row and its note
    assert battery_bottom <= panel.divider_ys[1]
    status = ("Searching", "Position: (1, 2)", "Map searched: 5%", "Speed: 1.0 tiles/s",
              "Altitude: 50 m", "Battery: 90% · 3 min remaining")
    panel.draw(pygame.Surface(panel.rect.size), status, 60, False, False, {}, (0, 0), False,
               person="Hiker", elapsed_hours=1.0, weather="NIGHT")


# --- Where the person goes ---

def _spawn_shares(weather):
    """(share among trees, share on trails, average distance from the lkp) of a hiker's spawn map."""
    import math
    from simulation import Simulation
    from probability import person_spawn_map, tree_density
    from target_identifier import TRAIL
    sim = Simulation(40, 30, seed=2, log=lambda *_: None)
    terrain, lkp = sim.terrain, (20, 15)
    grid = terrain.terrain
    spawn = person_spawn_map(grid, terrain.elevation, lkp, "HIKER", 1.0, weather=weather)
    total = sum(map(sum, spawn))
    cells = [(x, y, w / total) for y, row in enumerate(spawn) for x, w in enumerate(row)]
    trees = sum(w for x, y, w in cells if tree_density(grid, (x, y)) >= 0.5)
    trails = sum(w for x, y, w in cells if grid[y][x] == TRAIL)
    distance = sum(w * math.dist((x, y), lkp) for x, y, w in cells)
    return trees, trails, distance


def test_in_rain_the_person_shelters_under_trees():
    clear, rain = _spawn_shares("CLEAR"), _spawn_shares("RAIN")
    assert rain[0] > clear[0] * 1.3


def test_in_fog_the_person_keeps_to_trails_and_stays_closer():
    clear, fog = _spawn_shares("CLEAR"), _spawn_shares("FOG")
    assert fog[1] > clear[1] * 1.5
    assert fog[2] < clear[2]


def test_at_night_the_person_stops_close_to_where_they_were_seen():
    clear, night = _spawn_shares("CLEAR"), _spawn_shares("NIGHT")
    assert night[2] < clear[2] - 1


def test_the_drone_searches_with_the_weather_in_mind():
    from simulation import Simulation
    logs = []
    sim = Simulation(40, 30, seed=2, log=logs.append)
    sim.weather = "RAIN"
    sim.post_lkp_setup((20, 15), person_type="HIKER")
    rainy = sim.probability_map
    assert any("taken shelter under trees" in line for line in logs)
    sim.weather = "CLEAR"
    sim.post_lkp_setup((20, 15), person_type="HIKER")
    assert rainy != sim.probability_map


@pytest.mark.parametrize("weather", ["NIGHT", "FOG"])
def test_color_layers_stay_bright_in_bad_weather(weather):
    import pygame
    from renderer import Renderer
    from simulation import Simulation
    pygame.init()
    screen = pygame.display.set_mode((1000, 700))
    r = Renderer(screen, 30, 24, 250)
    sim = Simulation(30, 24, seed=4, log=lambda *_: None)
    sim.post_lkp_setup((15, 12))
    try:
        def view(weather, layer):
            r.views["elevation"] = layer
            sim.set_weather(weather)
            for _ in range(3):
                r.update(1 / 60, (0, 0))
                r.draw(sim, None, None)
            return pygame.surfarray.array3d(screen.subsurface(r.view_rect)).astype(int)
        clear = view("CLEAR", True)
        layered, plain = view(weather, True), view(weather, False)
        # The elevation colors are drawn over the weather: much closer to how they look in clear weather.
        assert np.abs(layered - clear).mean() < 0.6 * np.abs(plain - clear).mean()
        assert np.abs(layered - clear).mean() < 40
    finally:
        r.close()
        pygame.quit()


def test_rain_only_redraws_around_the_streaks():
    import pygame
    from weather import WeatherLayer
    pygame.init()

    class View:
        def __init__(self):
            self.view_rect = pygame.Rect(0, 0, 400, 300)
            self.zoom, self.ui_scale = 1.0, 1.0
    layer, view = WeatherLayer(), View()
    screen = pygame.Surface((400, 300))
    for _ in range(5):
        layer._dt = 1 / 60
        layer._draw_rain(screen, view, view.view_rect)
    # Only the streaks from the last frame are left on the layer: the old ones were cleared.
    alpha = pygame.surfarray.array_alpha(layer._rain_layer)
    drawn = sum(rect.width * rect.height for rect in layer._rain_dirty)
    assert 0 < np.count_nonzero(alpha) <= drawn
    assert drawn < 0.2 * 400 * 300                               # a small part of the view
