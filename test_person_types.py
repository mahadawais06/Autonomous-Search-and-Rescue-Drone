"""Tests for the four kinds of missing person and where they spawn."""

from collections import Counter

import config
from mission import Mission
from probability import person_spawn_map
from simulation import Simulation
from target_identifier import (EMPTY, TREE, WATER, SAND, MOUNTAIN, MOUNTAIN_TOP, BLOCKING_TILES,
                               PERSON_TYPE_WEIGHTS, place_objects, is_person, find_person,
                               person_weight, elevation_weight, terrain_weight)

LOW, HIGH = config.MIN_ELEVATION, config.MAX_ELEVATION


def mixed_map():
    """
    Columns from low to high ground: water, sand, grass, trees, mountain, mountain top.
    Returns (grid, elevation), both indexed [y][x].
    """
    row = [WATER] * 3 + [SAND] * 2 + [EMPTY] * 3 + [TREE] * 3 + [MOUNTAIN] * 3 + [MOUNTAIN_TOP] * 2
    heights = [-35, -32, -30, -20, -15, 0, 5, 10, 15, 20, 25, 40, 45, 50, 65, 70]
    return [list(row) for _ in range(10)], [list(heights) for _ in range(10)]


def spawn_counts(kind, runs=300):
    """Terrain each kind lands on over many placements, with no last known position."""
    grid, elevation = mixed_map()
    tiles = Counter()
    for seed in range(runs):
        objects = place_objects(grid, {kind: 1}, seed=seed, people_on_mountains=True,
                                spawn_map=lambda k: person_spawn_map(grid, elevation, None, k))
        (pos, placed), = objects.items()
        assert placed == kind
        tiles[grid[pos[1]][pos[0]]] += 1
    return tiles


def on_mountains(tiles):
    return tiles[MOUNTAIN] + tiles[MOUNTAIN_TOP]


# --- Where each kind spawns ---

def test_person_placeholder_becomes_a_kind():
    grid, _ = mixed_map()
    kinds = {t for seed in range(50)
             for t in place_objects(grid, {"PERSON": 1}, seed=seed).values()}
    assert kinds <= set(PERSON_TYPE_WEIGHTS)
    assert len(kinds) > 1


def test_climbers_are_mostly_on_mountains():
    tiles = spawn_counts("CLIMBER")
    assert on_mountains(tiles) > 0.6 * sum(tiles.values())


def test_hikers_go_on_mountains_but_less_than_climbers():
    hikers, climbers = spawn_counts("HIKER"), spawn_counts("CLIMBER")
    assert on_mountains(hikers) > 0
    assert on_mountains(hikers) < on_mountains(climbers)
    assert tiles_on(hikers, TREE, EMPTY) > tiles_on(hikers, WATER, SAND)


def tiles_on(tiles, *codes):
    return sum(tiles[c] for c in codes)


def test_swimmers_favor_water_and_low_ground():
    tiles = spawn_counts("SWIMMER")
    assert tiles_on(tiles, WATER, SAND) > 0.7 * sum(tiles.values())


def test_everyone_can_be_on_a_mountain_but_nobody_on_a_peak():
    grid, elevation = mixed_map()
    for kind in PERSON_TYPE_WEIGHTS:
        weights = person_spawn_map(grid, elevation, None, kind)
        assert weights[0][12] > 0       # a MOUNTAIN tile
        assert weights[0][15] == 0      # a MOUNTAIN_TOP tile: the no-person zone


def test_mountain_chance_ranks_climber_hiker_normal_swimmer():
    grid, elevation = mixed_map()
    peak = {k: person_spawn_map(grid, elevation, None, k)[0][13] for k in PERSON_TYPE_WEIGHTS}
    assert peak["CLIMBER"] > peak["HIKER"] > peak["TOURIST"] > peak["SWIMMER"]


# --- Elevation ---

def test_elevation_weight_peaks_at_each_kinds_favorite_height():
    assert elevation_weight(0.85, "CLIMBER") == 1.0
    assert elevation_weight(0.85, "CLIMBER") > elevation_weight(0.3, "CLIMBER")
    assert elevation_weight(0.15, "SWIMMER") > elevation_weight(0.8, "SWIMMER")
    assert elevation_weight(0.5, "ANIMAL") == 1.0   # not a person: no effect


def test_height_changes_the_weight_on_the_same_terrain():
    grid = [[MOUNTAIN]]
    assert person_weight(grid, (0, 0), "CLIMBER", 0.9) > person_weight(grid, (0, 0), "CLIMBER", 0.5)
    assert person_weight(grid, (0, 0), "CLIMBER") == terrain_weight(MOUNTAIN, "CLIMBER")


def test_climbers_get_farther_up_mountains_from_the_lkp():
    """Climbers cross mountain tiles cheaply, so the far side of the range loses less to distance."""
    grid, elevation = mixed_map()
    lkp = (6, 5)    # on open ground
    climber = person_spawn_map(grid, elevation, lkp, "CLIMBER")
    tourist = person_spawn_map(grid, elevation, lkp, "TOURIST")
    near, far = (11, 5), (13, 5)
    assert climber[5][far[0]] / climber[5][near[0]] > tourist[5][far[0]] / tourist[5][near[0]]


# --- Placement rules ---

def test_nothing_is_placed_on_a_peak():
    grid, _ = mixed_map()
    for seed in range(30):
        objects = place_objects(grid, {"CLIMBER": 1, "ANIMAL": 5, "ROCK": 5},
                                seed=seed, people_on_mountains=True)
        assert all(grid[y][x] not in BLOCKING_TILES for x, y in objects)


def test_probability_map_is_used():
    grid, _ = mixed_map()
    probability = [[0.0] * 16 for _ in range(10)]
    probability[5][7] = 1.0   # only one tile possible
    for seed in range(20):
        objects = place_objects(grid, {"TOURIST": 1}, seed=seed, probability=probability)
        assert list(objects) == [(7, 5)]


def test_zero_weight_everywhere_falls_back_to_any_tile():
    grid, _ = mixed_map()
    probability = [[0.0] * 16 for _ in range(10)]
    objects = place_objects(grid, {"HIKER": 1}, seed=1, probability=probability)
    assert list(objects.values()) == ["HIKER"]


# --- Finding them ---

def test_every_kind_counts_as_found():
    for kind in PERSON_TYPE_WEIGHTS:
        assert is_person(kind)
        assert find_person([((2, 2), kind, 100)]) == (2, 2)
    assert not is_person("ANIMAL")


def test_mission_reports_the_kind():
    grid = [[EMPTY] * 5 for _ in range(5)]
    mission = Mission(grid, {(2, 3): "SWIMMER"})
    assert mission.look((2, 2)) == ("found", (2, 3))
    assert mission.known[(2, 3)] == "SWIMMER"
    assert mission.status()[0].startswith("Swimmer found")


def test_drone_finds_a_climber_on_a_mountain():
    """The climber is on a mountain, half hidden by trees from the start tile."""
    sim = Simulation(9, 9, speed=2.0, seed=0, log=lambda *_: None, acceleration=None)
    terrain = [[EMPTY] * 9 for _ in range(9)]
    for y in range(9):
        terrain[y][6] = terrain[y][7] = terrain[y][8] = MOUNTAIN
    terrain[0][1] = TREE                       # only an UNKNOWN from the start tile
    sim.terrain.terrain = terrain
    sim.new_mission({(6, 0): "CLIMBER"})
    for _ in range(64 * 20):
        sim.update(1 / 64)
        if sim.mission.found:
            break
    assert sim.mission.found == (6, 0)
    assert terrain[sim.drone.pos[1]][sim.drone.pos[0]] not in BLOCKING_TILES


# --- Sidebar: who we're looking for, and time elapsed ---

def test_simulation_names_the_kind_of_person():
    sim = Simulation(7, 7, seed=0, log=lambda *_: None)
    assert sim.person_label() is None           # no mission yet
    sim.terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    sim.new_mission({(6, 6): "HIKER"})
    assert sim.person_label() == "Hiker"


def test_elapsed_time_counts_real_seconds_as_hours():
    sim = Simulation(7, 7, seed=0, log=lambda *_: None)
    sim.terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    sim.new_mission({(6, 6): "HIKER"})
    sim.coverage_done = True                    # hover, so the hiker isn't found and the clock runs
    for _ in range(90 * 4):
        sim.update(1 / 4)                       # 90 seconds
    assert abs(sim.elapsed_hours - 90 / 3600) < 1e-9


def test_clock_stops_once_the_person_is_found_and_restarts_each_mission():
    sim = Simulation(7, 7, seed=0, log=lambda *_: None)
    sim.terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    sim.new_mission({(0, 3): "TOURIST"})         # in view at the start: found right away
    sim.update(10.0)
    assert sim.elapsed == 0.0
    sim.new_mission({(6, 6): "TOURIST"})
    sim.update(0.25)
    assert sim.elapsed == 0.25


def test_hours_are_shown_as_a_clock():
    from sidebar import format_hours
    assert format_hours(0.0) == "0:00:00"
    assert format_hours(43 / 3600) == "0:00:43"
    assert format_hours(2.5 + 43 / 3600) == "2:30:43"


def test_time_since_seen_adds_mission_time_to_the_time_entered_at_setup():
    sim = Simulation(7, 7, seed=0, log=lambda *_: None)
    sim.terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    sim.setup_elapsed_hours = 2.5
    sim.new_mission({(6, 6): "HIKER"})
    sim.coverage_done = True
    for _ in range(60 * 4):
        sim.update(1 / 4)                       # one minute of searching
    assert abs(sim.hours_since_seen - (2.5 + 60 / 3600)) < 1e-9



# --- The map the drone searches by ---

def test_drone_searches_with_the_missing_persons_own_map():
    import math
    from probability import normalize
    for seed in range(8):
        sim = Simulation(30, 24, seed=seed, log=lambda *_: None)
        sim.post_lkp_setup((15, 12))
        kind = next(t for t in sim.mission.objects.values() if is_person(t))
        expected = normalize(person_spawn_map(sim.terrain.terrain, sim.terrain.elevation,
                                              sim.lkp, kind))
        prob = sim.probability_map
        # The drone searches by a live belief whose prior is exactly this map (the belief
        # itself has already been lowered by the first look at launch).
        assert sim.mission.probability is sim.belief
        prior = sim.belief.prior / sim.belief.prior.sum()
        assert all(math.isclose(prior[y][x], prob[y][x], rel_tol=1e-9, abs_tol=1e-15)
                   for y in range(24) for x in range(30))
        assert math.isclose(sum(map(sum, prob)), 1.0)
        # Same shape as the person's spawn map wherever the person could be.
        (px, py), = [p for p, t in sim.mission.objects.items() if is_person(t)]
        assert prob[py][px] > 0
        ratio = prob[py][px] / expected[py][px]
        for y in range(0, 24, 5):
            for x in range(0, 30, 5):
                if prob[y][x] > 0:
                    assert math.isclose(prob[y][x], expected[y][x] * ratio, rel_tol=1e-9)


def test_climber_map_puts_more_weight_on_mountains_than_the_general_map():
    from probability import build_probability_map
    grid, elevation = mixed_map()
    sim = Simulation(16, 10, seed=0, log=lambda *_: None)
    sim.terrain.terrain, sim.terrain.elevation = grid, elevation
    sim.new_mission({(13, 0): "CLIMBER"})
    general = build_probability_map(grid, elevation, None)
    mountain = lambda m: sum(m[y][x] for y in range(10) for x in range(11, 16))
    assert mountain(sim.probability_map) > mountain(general)


def test_unknown_kind_keeps_the_general_map():
    sim = Simulation(7, 7, seed=0, log=lambda *_: None)
    sim.terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    sim.new_mission({(6, 6): "PERSON"})
    from probability import build_probability_map
    assert sim.probability_map == build_probability_map(sim.terrain.terrain,
                                                        sim.terrain.elevation, sim.lkp)


def test_exploring_checks_mountain_edges_and_finds_a_climber_there():
    """Nothing points the drone at the climber: exploring has to search the mountains."""
    sim = Simulation(9, 9, speed=2.0, seed=0, log=lambda *_: None, acceleration=None)
    terrain = [[EMPTY] * 9 for _ in range(9)]
    for y in range(9):
        terrain[y][7] = terrain[y][8] = MOUNTAIN
    sim.terrain.terrain = terrain
    sim.new_mission({(7, 8): "CLIMBER"})
    for _ in range(64 * 120):
        sim.update(1 / 64)
        if sim.mission.found:
            break
    assert sim.mission.found == (7, 8)


def test_sidebar_rows_never_overlap_their_labels():
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from sidebar import Sidebar
    pygame.init()

    class Recording(pygame.Surface):
        """A real surface that remembers where each picture (e.g. a line of text) was drawn."""
        def blit(self, image, dest, *args, **kwargs):
            self.drawn.append(image.get_rect(topleft=getattr(dest, "topleft", dest)))
            return super().blit(image, dest, *args, **kwargs)

    panel = Sidebar(250, 800)
    status = ("Searching", "Position: (12, 30)", "Map searched: 5%", "Speed: 3.0 tiles/s",
              "Altitude: 60 m", "Battery: 90%")
    row_y = panel.detail_rows[0] + panel.px(12)
    for person in ("Mountain climber", "A very long target description indeed"):
        surface = Recording((250, 800))
        surface.drawn = []
        panel._draw_status(surface, status, False, person, 0.01)
        texts = sorted((r for r in surface.drawn
                        if abs(r.centery - row_y) <= 1 and r.left > panel.pad + panel.px(20)),
                       key=lambda r: r.left)
        value, label = texts[0], texts[-1]
        assert value.right <= label.left          # value and "Target" label don't touch
        assert label.right <= panel.rect.width


def make_panel():
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from sidebar import Sidebar
    pygame.init()
    return Sidebar(250, 800)


def test_person_menu_opens_picks_an_option_and_closes():
    panel = make_panel()
    assert panel.handle_setup_click(panel.person_selector_rect.center)
    assert panel.person_dropdown_open
    assert panel.handle_setup_click(panel.person_option_rects["HIKER"].center)
    assert panel.selected_person_type == "HIKER"
    assert not panel.person_dropdown_open


def test_clicking_away_closes_the_menu_without_changing_the_choice():
    panel = make_panel()
    panel.handle_setup_click(panel.person_selector_rect.center)
    assert panel.handle_setup_click((600, 400))            # on the map: closes the menu, doesn't start
    assert not panel.person_dropdown_open
    assert panel.selected_person_type == "TOURIST"


def test_person_menu_works_with_the_keyboard():
    import pygame
    panel = make_panel()
    panel.handle_setup_click(panel.person_selector_rect.center)
    key = lambda k: pygame.event.Event(pygame.KEYDOWN, key=k)
    assert panel.handle_setup_key(key(pygame.K_UP))        # Tourist -> Swimmer
    assert panel.handle_setup_key(key(pygame.K_RETURN))
    assert panel.selected_person_type == "SWIMMER"
    assert not panel.handle_setup_key(key(pygame.K_UP))    # menu closed: keys are left for the game


def test_hours_and_minutes_arrows_change_the_time():
    panel = make_panel()                                   # starts at 1:00
    panel.handle_setup_click(panel.steppers[("hours", +1)].center)
    assert panel.elapsed_minutes == 120
    panel.handle_setup_click(panel.steppers[("minutes", +1)].center)
    assert panel.elapsed_minutes == 125
    panel.handle_setup_click(panel.steppers[("minutes", -1)].center)
    panel.handle_setup_click(panel.steppers[("minutes", -1)].center)
    assert panel.elapsed_minutes == 115                    # 1:55: minutes borrow from the hour


def test_time_never_goes_below_zero_or_above_the_limit():
    from sidebar import MAX_ELAPSED_HOURS
    panel = make_panel()
    for _ in range(5):
        panel.step_elapsed("hours", -1)
    assert panel.elapsed_minutes == 0
    for _ in range(200):
        panel.step_elapsed("hours", +1)
    assert panel.elapsed_minutes == MAX_ELAPSED_HOURS * 60


def test_mouse_wheel_over_a_box_changes_it():
    panel = make_panel()
    assert panel.handle_setup_wheel(panel.minutes_rect.center, 1)
    assert panel.elapsed_minutes == 65
    assert panel.handle_setup_wheel(panel.hours_rect.center, -1)
    assert panel.elapsed_minutes == 5
    assert not panel.handle_setup_wheel((600, 400), 1)     # elsewhere: nothing happens


def type_into(panel, field, keys):
    import pygame
    panel.handle_setup_click(getattr(panel, f"{field}_rect").midleft)
    for key in keys:
        if isinstance(key, str):
            event = pygame.event.Event(pygame.KEYDOWN, key=pygame.key.key_code(key), unicode=key)
        else:
            event = pygame.event.Event(pygame.KEYDOWN, key=key, unicode="")
        assert panel.handle_setup_key(event)


def test_typing_hours_and_minutes():
    import pygame
    panel = make_panel()                                   # 1:00
    type_into(panel, "hours", ["3", pygame.K_TAB, "4", "5", pygame.K_RETURN])
    assert panel.elapsed_minutes == 3 * 60 + 45
    assert panel.editing_field is None


def test_typed_numbers_stay_within_limits():
    import pygame
    from sidebar import MAX_ELAPSED_HOURS
    panel = make_panel()
    type_into(panel, "minutes", ["9", "0", pygame.K_RETURN])
    assert panel.elapsed_minutes == 60 + 59                # minutes top out at 59
    type_into(panel, "hours", ["9", "9", pygame.K_RETURN])
    assert panel.elapsed_minutes == MAX_ELAPSED_HOURS * 60  # hours top out at the limit


def test_escape_cancels_typing_and_clicking_away_keeps_it():
    import pygame
    panel = make_panel()
    type_into(panel, "hours", ["5", pygame.K_ESCAPE])
    assert panel.elapsed_minutes == 60                     # unchanged
    type_into(panel, "hours", ["2"])
    assert not panel.handle_setup_click((600, 400))        # a map click isn't swallowed...
    assert panel.elapsed_minutes == 120                    # ...but what was typed is kept


def test_backspace_and_arrows_while_typing():
    import pygame
    panel = make_panel()
    type_into(panel, "minutes", ["4", "7", pygame.K_BACKSPACE, pygame.K_RETURN])
    assert panel.elapsed_minutes == 64
    type_into(panel, "minutes", [pygame.K_UP])             # arrow keys still step
    assert panel.elapsed_minutes == 65


def test_typing_a_map_size_keeps_it_between_20_and_100():
    import pygame
    panel = make_panel()
    type_into(panel, "width", ["7", "3", pygame.K_TAB, "1", "2", "0", pygame.K_RETURN])
    assert panel.map_size == (73, 100)


def test_setup_controls_stay_inside_the_status_area():
    from sidebar import Sidebar, MIN_HEIGHT
    for panel in (make_panel(), Sidebar(250, MIN_HEIGHT), Sidebar(350, 1000, 1.25)):
        for rect in (panel.person_selector_rect, *panel.setup_boxes.values()):
            assert panel.rect.contains(rect)
            assert rect.bottom <= panel.divider_ys[1]


def test_landscape_controls_pick_cover_and_toggle_fields_and_trails():
    from sidebar import Sidebar, MIN_HEIGHT
    panel = make_panel()
    assert panel.landscape == {"cover": "MIXED", "fields": True, "trails": True}
    assert panel.handle_setup_click(panel.cover_rects["PLAINS"].center)
    assert panel.handle_setup_click(panel.landscape_switch_rects["fields"].center)
    assert panel.landscape == {"cover": "PLAINS", "fields": False, "trails": True}
    panel.handle_setup_click(panel.landscape_switch_rects["fields"].center)
    assert panel.landscape["fields"]
    for p in (panel, Sidebar(250, MIN_HEIGHT), Sidebar(350, 1000, 1.25)):   # fits where the layers go
        for rect in (p.cover_rect, *p.landscape_switch_rects.values()):
            assert p.landscape_area.contains(rect) and p.rect.contains(rect)


def test_landscape_section_replaces_the_layers_only_before_the_mission():
    import numpy as np
    import pygame
    panel = make_panel()
    surface = pygame.Surface((250, 800))
    args = dict(status=None, fps=60, paused=False, show_hidden=False, views={}, mouse_pos=(0, 0))
    panel.draw(surface, waiting_for_lkp=True, **args)
    setup = pygame.surfarray.array3d(surface)[:, panel.landscape_area.top:panel.landscape_area.bottom].copy()
    surface.fill((0, 0, 0))
    panel.draw(surface, waiting_for_lkp=False, **{**args, "status": ["Searching", "", "", "", "", "", ""]})
    mission = pygame.surfarray.array3d(surface)[:, panel.landscape_area.top:panel.landscape_area.bottom]
    assert setup.max() > 0 and not np.array_equal(setup, mission)


def test_map_size_boxes_step_by_five_between_20_and_100():
    panel = make_panel()
    assert panel.map_size == (50, 40)
    panel.handle_setup_click(panel.steppers[("width", +1)].center)
    assert panel.map_size == (55, 40)
    panel.handle_setup_wheel(panel.height_rect.center, -1)
    assert panel.map_size == (55, 35)
    for _ in range(30):
        panel.step("width", +1)
        panel.step("height", -1)
    assert panel.map_size == (100, 20)
    assert panel.at_limit("width", +1) and panel.at_limit("height", -1)


def test_start_screen_text_stays_inside_the_sidebar():
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from sidebar import Sidebar
    pygame.init()
    panel = Sidebar(250, 800)
    surface = pygame.Surface((800, 800))
    surface.fill((0, 0, 0))
    panel._draw_status(surface, None, True)
    beyond = pygame.surfarray.array3d(surface)[panel.rect.width:, :, :]
    assert beyond.max() == 0                      # nothing drawn past the panel's edge

# --- Mountain rules: only the very tip is off-limits ---

def test_hikers_favor_high_ground_near_mountains():
    grid, elevation = mixed_map()
    tiles = spawn_counts("HIKER")
    assert tiles[MOUNTAIN] > tiles[WATER] + tiles[SAND]
    weights = person_spawn_map(grid, elevation, None, "HIKER")
    assert weights[0][11] > weights[0][6]       # mountain slope beats low grass
    assert weights[0][14] == 0                  # never on a peak


def test_drone_flies_over_mountains_but_not_peaks():
    sim = Simulation(9, 9, speed=2.0, seed=0, log=lambda *_: None, acceleration=None)
    terrain = [[EMPTY] * 9 for _ in range(9)]
    for y in range(9):
        terrain[y][4] = MOUNTAIN                 # a ridge the drone can fly over
    terrain[0][8] = MOUNTAIN_TOP                 # a peak it can't
    sim.terrain.terrain = terrain
    sim.new_mission({})
    sim.coverage_done = True
    sim.send_drone((8, 4))
    for _ in range(64 * 10):
        sim.update(1 / 64)
    assert sim.drone.pos == (8, 4)               # straight over the ridge
    sim.send_drone((8, 0))
    assert not sim.drone.moving                  # peaks stay off-limits


def test_drone_searches_mountain_tiles_and_finds_a_hiker_there():
    sim = Simulation(9, 9, speed=2.0, seed=0, log=lambda *_: None, acceleration=None)
    terrain = [[EMPTY] * 9 for _ in range(9)]
    for y in range(9):
        for x in range(5, 9):
            terrain[y][x] = MOUNTAIN             # a whole mountain range
    sim.terrain.terrain = terrain
    sim.new_mission({(7, 7): "HIKER"})           # deep inside the range
    for _ in range(64 * 120):
        sim.update(1 / 64)
        if sim.mission.found:
            break
    assert sim.mission.found == (7, 7)


def test_hiker_probability_map_leans_to_high_ground():
    """On the same map, a hiker's map puts far more weight on high ground than a tourist's."""
    def high_share(sim):
        pm, el = sim.probability_map, sim.terrain.elevation
        return sum(pm[y][x] for y in range(40) for x in range(50)
                   if (el[y][x] - LOW) / (HIGH - LOW) >= 0.4)   # hills and lower slopes (about 220 m up)
    for seed in range(4):
        maps = {}
        for kind in ("HIKER", "TOURIST"):
            sim = Simulation(50, 40, seed=seed, log=lambda *_: None)
            sim.post_lkp_setup((25, 20), person_type=kind)
            maps[kind] = sim
        assert high_share(maps["HIKER"]) > 1.5 * high_share(maps["TOURIST"])
        hiker = maps["HIKER"]
        assert all(hiker.probability_map[y][x] == 0 for y in range(40) for x in range(50)
                   if hiker.terrain.terrain[y][x] == MOUNTAIN_TOP)   # never on a peak
