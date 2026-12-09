"""
Flying under the canopy: when the drone drops below the trees, how it gets in and out (only
through clearings), that it never flies into the branches or short trees, and how it's drawn
(bigger the higher it flies, hidden by the crowns when under them).
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

import config
from sim_config import SimConfig
from simulation import Simulation
from target_identifier import CONIFER, EMPTY, TREE, FOREST_TILES


def run_until_under(seeds=(2, 1, 3, 7), **config_changes):
    """A simulation flying under the trees (first seed where the drone decides to)."""
    for seed in seeds:
        sim = Simulation(50, 40, seed=seed, log=lambda *_: None,
                         config=SimConfig(battery_capacity=900, **config_changes))
        sim.post_lkp_setup((25, 20))
        while sim.elapsed < 300 and sim.outcome is None:
            sim.update(0.1)
            if sim.under_canopy and sim.drone.route is not None:
                return sim
    pytest.skip("the drone never went under the trees on these maps")


def deeper_under(sim):
    """Fly on until the drone has entered (and looked from) a tile under tall trees."""
    for _ in range(600):
        sim.update(0.05)
        if (sim.under_canopy and sim.terrain.can_fly_under(sim.drone.pos)
                and sim.traveled_path[-1] == sim.drone.pos and sim.canopy_cover() > 0.5):
            return sim
    pytest.skip("didn't get deep under the trees")


# --- Where it can fly low ---

def test_only_tall_woods_can_be_flown_under():
    sim = Simulation(50, 40, seed=3, log=lambda *_: None)
    t = sim.terrain
    low = t.low_blocked_mask()
    assert (low | ~t.blocked_mask()).all() and (low >= t.blocked_mask()).all()   # every obstacle stays one
    for y in range(t.height):
        for x in range(t.width):
            code = t.terrain[y][x]
            if code in FOREST_TILES:
                room = t.vegetation_height(x, y) * config.CROWN_BASE_SHARE - config.CROWN_MARGIN
                assert t.can_fly_under((x, y)) == (room >= config.UNDER_CANOPY_HEIGHT)
                if not t.is_blocked((x, y)):
                    assert low[y, x] == (not t.can_fly_under((x, y)))   # short trees: can't get under them
            else:
                assert not t.can_fly_under((x, y))
                assert low[y, x] == t.is_blocked((x, y))


def test_low_flight_stays_above_the_ground_and_below_the_branches():
    sim = Simulation(50, 40, seed=3, log=lambda *_: None)
    t = sim.terrain
    for y in range(0, t.height, 3):
        for x in range(0, t.width, 3):
            for pos in ((x, y), (x + 0.5, y), (x + 0.3, y + 0.7)):
                lowest, highest, preferred = t.low_flight(pos)
                assert lowest <= preferred <= highest
                assert lowest >= t.ground_altitude(pos) + config.LOW_CLEARANCE - 1e-6
            if t.can_fly_under((x, y)):
                _, highest, _ = t.low_flight((x, y))
                assert highest <= t._tile_metres(x, y) + t.crown_base(x, y) - config.CROWN_MARGIN + 1e-6


def test_canopy_cover_is_zero_in_the_open_and_full_under_tall_trees():
    sim = Simulation(50, 40, seed=3, log=lambda *_: None)
    t = sim.terrain
    under = next((x, y) for y in range(t.height) for x in range(t.width) if t.can_fly_under((x, y)))
    clearing = next((x, y) for y in range(t.height) for x in range(t.width) if t.terrain[y][x] == EMPTY)
    assert t.canopy_over(under, t.low_flight(under)[2]) == pytest.approx(1.0)
    assert t.canopy_over(clearing, t.low_flight(clearing)[2]) == 0.0
    assert t.canopy_over(under, 5000) == 0.0                  # high above the trees


# --- When it decides to go under ---

def test_dense_canopy_goal_is_worth_going_under_but_open_ground_is_not():
    sim = Simulation(50, 40, seed=3, log=lambda *_: None)
    sim.post_lkp_setup((25, 20))
    t = sim.terrain
    sim.belief.weight[:] = 1.0
    open_tile = next((x, y) for y in range(t.height) for x in range(t.width)
                     if t.terrain[y][x] == EMPTY and not t.is_blocked((x, y)))
    assert not sim._worth_going_under(open_tile)
    candidates = [(x, y) for y in range(2, t.height - 2) for x in range(2, t.width - 2)
                  if t.terrain[y][x] == CONIFER and t.can_fly_under((x, y))]
    for tile in candidates:
        sim.belief.weight[:] = 1.0
        sim.boost_area([tile], 1000)                        # plenty at stake there
        if sim._worth_going_under(tile):
            above, below = sim._above_and_below_pod(tile)
            assert below > above
            return
    pytest.skip("no dense conifer stand on this map")


def test_never_goes_under_when_turned_off_or_with_threshold_detection():
    for changes in ({"under_canopy": False}, {"detection": "threshold"}):
        sim = Simulation(50, 40, seed=2, log=lambda *_: None, config=SimConfig(battery_capacity=900, **changes))
        sim.post_lkp_setup((25, 20))
        sim.run_headless(max_seconds=300)
        assert sim.dives == 0 and sim.time_under_canopy == 0


# --- Going in, flying under, coming out ---

def test_goes_in_and_out_only_through_clearings_and_never_into_branches():
    sim = run_until_under()
    t = sim.terrain
    seen = []
    while sim.elapsed < 600 and sim.outcome is None:
        before = sim.canopy_phase
        sim.update(0.1)
        if sim.canopy_phase in ("descending", "climbing"):
            assert t.is_clearing(sim.drone.pos), "dropped in or climbed out through the trees"
            assert sim.drone.route is None or sim.drone.route.next_cell is None
        if sim.under_canopy:
            assert sim.drone.altitude <= sim.altitude_ceiling() + 1e-6
            assert not sim._low_grid().grid[sim.drone.pos[1], sim.drone.pos[0]]
        assert sim.drone.altitude >= sim.altitude_floor() - 1e-6
        if before != sim.canopy_phase:
            seen.append(sim.canopy_phase)
    assert "climbing" in seen or sim.outcome is not None
    for a, b in zip(sim.traveled_path, sim.traveled_path[1:]):
        assert a == b or t.safe_step(a, b)
    assert sim.collisions_prevented == 0


def test_looks_under_the_trees_see_the_forest_floor():
    sim = deeper_under(run_until_under())
    m = sim.mission
    tile = next(t for t in m.last_fov if sim.terrain.terrain[t[1]][t[0]] in FOREST_TILES) \
        if any(sim.terrain.terrain[t[1]][t[0]] in FOREST_TILES for t in m.last_fov) else sim.drone.pos
    m.under_canopy = True
    below = m.pod(100, tile)
    m.under_canopy = False
    above = m.pod(100, tile)
    assert below > above
    assert len(m.last_fov) <= 9                   # a short view between the trunks


def test_moves_slowly_under_the_trees():
    sim = run_until_under()
    assert sim.drone.route.speed == pytest.approx(sim.speed * config.UNDER_CANOPY_SPEED)
    assert "under the canopy" in sim.status()[0].lower()


def test_an_order_elsewhere_climbs_out_through_a_clearing_first():
    sim = run_until_under()
    far = next((x, y) for y in range(sim.terrain.height) for x in range(sim.terrain.width)
               if (x, y) in sim.reachable_tiles() and abs(x - sim.drone.pos[0]) + abs(y - sim.drone.pos[1]) > 20
               and not sim.terrain.is_blocked((x, y)))
    sim.send_drone(far)
    assert sim.canopy_phase in ("exiting", "climbing")
    assert sim.drone.moving
    for _ in range(3000):
        sim.update(0.1)
        if sim.drone.pos == far or sim.outcome is not None:
            break
    assert sim.drone.pos == far or sim.outcome is not None
    assert sim.canopy_phase is None


def test_low_battery_under_the_trees_still_gets_home():
    sim = run_until_under()
    sim.battery.charge = sim.battery.capacity * 0.2
    for _ in range(4000):
        sim.update(0.1)
        if sim.outcome is not None or sim.landed:
            break
    assert sim.outcome != "battery_depleted"
    assert sim.drone.pos == sim.start


# --- Drawing ---

def test_drone_is_drawn_bigger_the_higher_it_flies():
    from renderer import Renderer
    low = Renderer.drone_scale(50, 60)
    high = Renderer.drone_scale(400, 60)
    near_ground = Renderer.drone_scale(50, 3)
    assert high > low > near_ground


def test_drawing_the_drone_under_the_trees():
    import pygame
    from renderer import Renderer
    sim = deeper_under(run_until_under())
    pygame.init()
    screen = pygame.display.set_mode((1200, 800))
    r = Renderer(screen, sim.terrain.width, sim.terrain.height, 250)
    try:
        r.update(1 / 60, (0, 0))
        r.draw(sim, None, None)
        assert sim.canopy_cover() > 0.5
        center = tuple(round(v) for v in r.tile_center(sim.drone_draw_pos()))
        under = screen.get_at(center)
        sim._reset_canopy()                       # same frame drawn above the trees
        r.draw(sim, None, None)
        above = screen.get_at(center)
        assert under != above
    finally:
        r.close()
        pygame.quit()
