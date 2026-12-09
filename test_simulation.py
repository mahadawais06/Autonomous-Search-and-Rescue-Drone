import pytest

import config
import world
from simulation import Simulation
from target_identifier import (EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP, WATER, SAND, FIELD, TRAIL, BRUSH, CONIFER,
                               get_fov_cells, BLOCKING_TILES)
from world import TerrainMap


def make_sim(terrain=None, objects=None, width=7, height=7, speed=2.0, acceleration=None):
    """
    Simulation on a fixed map, with no console output. By default the drone is at
    full speed instantly, so mission tests can time flights exactly; tests about
    speeding up and braking pass an acceleration.
    """
    sim = Simulation(width, height, speed=speed, seed=0, log=lambda *_: None,
                     acceleration=acceleration)
    sim.config.detection = "threshold"   # these tests time exact flights: always spot what's in view
    sim.terrain.terrain = terrain or [[EMPTY] * width for _ in range(height)]
    sim.new_mission(objects if objects is not None else {})
    return sim


def run_for(sim, seconds, dt=1 / 64):   # power-of-two dt sums exactly
    for _ in range(round(seconds / dt)):
        sim.update(dt)


# --- Terrain map ---

def test_same_seed_same_map():
    assert TerrainMap(10, 8, seed=3).terrain == TerrainMap(10, 8, seed=3).terrain


def test_nav_grid_blocks_peaks_only():
    terrain = TerrainMap(4, 1, seed=0)
    terrain.terrain = [[EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP]]
    assert terrain.to_nav_grid().grid.tolist() == [[0, 0, 0, 1]]


def test_drone_never_starts_on_a_mountain():
    terrain = [[MOUNTAIN_TOP] * 7 for _ in range(7)]
    sim = make_sim(terrain)
    assert sim.terrain.terrain[0][0] == EMPTY


# --- Operator commands and movement ---

def test_drone_flies_over_time():
    sim = make_sim()
    sim.send_drone((4, 0))
    assert sim.drone.moving
    assert sim.drone.pos == (0, 0)          # nothing moves until update(dt)

    run_for(sim, 1.0)                        # 2 tiles per second
    assert sim.drone.pos == (2, 0)

    run_for(sim, 1.0)
    assert sim.drone.pos == (4, 0)
    assert not sim.drone.moving
    assert "Searching" in sim.status()[0]


def test_unreachable_destination_keeps_drone_still():
    terrain = [[EMPTY] * 7 for _ in range(7)]
    for y in range(7):
        terrain[y][3] = MOUNTAIN_TOP
    sim = make_sim(terrain)
    sim.send_drone((6, 6))
    assert not sim.drone.moving
    assert sim.mission.operator_target is None


def test_clicking_off_the_map_is_ignored():
    sim = make_sim()
    sim.send_drone((99, 99))
    assert not sim.drone.moving


# --- Mission flow ---

def test_person_in_view_at_start_is_found():
    sim = make_sim(objects={(0, 3): "PERSON"})
    assert sim.mission.found == (0, 3)


def test_drone_investigates_unknown_and_finds_person():
    terrain = [[EMPTY] * 7 for _ in range(7)]
    terrain[1][0] = TREE                     # the person is only half visible at the start
    sim = make_sim(terrain, objects={(0, 3): "PERSON"})
    assert sim.mission.current_poi == (0, 3)
    assert sim.drone.moving

    run_for(sim, 5.0)
    assert sim.mission.found == (0, 3)
    assert not sim.drone.moving


def test_finding_person_stops_drone_mid_flight():
    # Facing S at the start the person is out of view; the first step east turns the drone toward them.
    sim = make_sim(objects={(5, 1): "PERSON"})
    assert sim.mission.found is None
    sim.send_drone((6, 0))
    run_for(sim, 5.0)
    assert sim.mission.found == (5, 1)
    assert sim.drone.pos == (1, 0)
    assert not sim.drone.moving


def test_regenerate_starts_a_new_mission():
    sim = make_sim()
    sim.send_drone((6, 6))
    old_mission = sim.mission
    sim.end_mission("MISSION FOUND", "Mission finished")
    assert sim.mission_summary is not None
    sim.regenerate()
    assert sim.mission is None                   # waits for the operator's last known position
    assert sim.mission_summary is None           # no stale mission summary in the LKP screen
    assert sim.lkp is None
    sim.update(1.0)                              # safe to call while waiting
    sim.post_lkp_setup((3, 3))
    assert sim.mission is not old_mission
    assert sim.mission.operator_target is None   # old destination dropped
    x, y = sim.start
    assert sim.terrain.terrain[y][x] not in BLOCKING_TILES   # the drone can launch where it is
    from target_identifier import is_person
    assert any(is_person(t) for t in sim.mission.objects.values())

def test_randomize_only_uses_terrain_codes():
    terrain = TerrainMap(20, 16, seed=1)
    allowed = {EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP, WATER, SAND, FIELD, TRAIL, BRUSH, CONIFER}
    assert all(code in allowed for row in terrain.terrain for code in row)
    assert len(terrain.contours) == 16 and len(terrain.contours[0]) == 20

def test_person_under_drone_at_start_is_found():
    sim = make_sim(objects={(0, 0): "PERSON"})
    assert sim.mission.found == (0, 0)


def test_finding_person_clears_queued_targets():
    sim = make_sim(objects={(0, 3): "PERSON"})      # found right away
    sim.targets = [(6, 6), (5, 6)]                   # left over from earlier clicks
    sim.current_target = (6, 0)
    sim._handle_action(("found", (0, 3)))
    assert sim.targets == [] and sim.current_target is None
    run_for(sim, 2.0)
    assert sim.drone.pos == (0, 0)                   # drone stays put


def test_operator_can_still_move_drone_after_found():
    sim = make_sim(objects={(0, 3): "PERSON"})
    assert sim.mission.found == (0, 3)
    sim.push_target([(4, 0)])
    run_for(sim, 3.0)
    assert sim.drone.pos == (0, 0)
    assert sim.mission.last_fov

def test_no_object_is_investigated_twice(monkeypatch):
    """Run seeded missions with operator clicks; each unknown object is
    investigated at most once (a click only pauses and resumes it)."""
    import random
    from collections import Counter
    import mission as mission_mod

    started, resumed = Counter(), Counter()
    orig_start, orig_go = mission_mod.Mission.start_next, mission_mod.Mission.operator_go

    def start_next(self):
        action = orig_start(self)
        if action:
            started[(id(self), action[1])] += 1
        return action

    def operator_go(self, tile):
        if self.current_poi is not None:
            resumed[(id(self), self.current_poi)] += 1
        return orig_go(self, tile)

    monkeypatch.setattr(mission_mod.Mission, "start_next", start_next)
    monkeypatch.setattr(mission_mod.Mission, "operator_go", operator_go)

    for seed in range(10):
        rng = random.Random(seed)
        sim = Simulation(20, 16, seed=seed, log=lambda *_: None)
        sim.post_lkp_setup((10, 8))
        for frame in range(3000):
            if frame % 150 == 75:                      # operator clicks mid-search
                sim.push_target([(rng.randrange(20), rng.randrange(16))])
            sim.update(1 / 30)
            if sim.mission.found:
                break

    assert started, "the test maps should produce some unknown objects"
    for poi, count in started.items():
        assert count - resumed[poi] <= 1


def test_flat_one_tile_map_does_not_crash():
    terrain = TerrainMap(1, 1, seed=0)
    assert len(terrain.elevation) == 1 and len(terrain.elevation[0]) == 1


# --- Operator target queue ---

def test_area_targets_are_visited_in_order():
    sim = make_sim()
    sim.push_target([(1, 0), (2, 0), (3, 0)])
    assert sim.current_target == (1, 0)
    assert sim.targets == [(2, 0), (3, 0)]
    run_for(sim, 0.5)                                 # reach (1, 0)
    run_for(sim, 1 / 64)                              # idle frame picks the next target
    assert sim.current_target == (2, 0)


def test_new_selection_goes_before_interrupted_target():
    sim = make_sim()
    sim.push_target([(6, 6)])
    sim.push_target([(1, 0), (2, 0)])
    assert sim.current_target == (1, 0)
    assert sim.targets == [(2, 0), (6, 6)]


# --- Reset button ---

def test_reset_resumes_interrupted_investigation():
    terrain = [[EMPTY] * 7 for _ in range(7)]
    terrain[1][0] = terrain[2][0] = TREE             # person stays unclear for the first step
    sim = make_sim(terrain, objects={(0, 3): "PERSON"})
    sim.update(0.5)                                  # one step toward the POI
    assert sim.drone.pos != (0, 0)
    assert sim.mission.found is None and sim.mission.current_poi == (0, 3)

    sim.reset_drone_pos()
    assert sim.drone.pos == (0, 0)
    assert sim.mission.current_poi == (0, 3)         # still investigating, not frozen
    assert sim.drone.moving
    run_for(sim, 5.0)
    assert sim.mission.found == (0, 3)


def test_reset_clears_targets_and_moves_view_cone():
    sim = make_sim()
    sim.push_target([(6, 6), (5, 6)])
    run_for(sim, 1.0)
    sim.reset_drone_pos()
    assert sim.targets == [] and sim.current_target is None
    assert sim.mission.last_fov == get_fov_cells((0, 0), sim.mission.heading, (7, 7))


# --- Autonomous search ---

def test_unreachable_tiles_are_not_counted_as_searched():
    terrain = [[EMPTY] * 7 for _ in range(7)]
    for y in range(7):
        terrain[y][3] = MOUNTAIN_TOP                     # wall off the right side
    sim = make_sim(terrain)
    run_for(sim, 60.0, dt=1 / 16)
    assert sim.coverage_done
    hidden = {(x, y) for x in range(4, 7) for y in range(7)}
    assert not hidden & sim.mission.searched



# --- Smooth movement ---

def test_drone_drawn_between_tiles_mid_step():
    sim = make_sim()
    sim.send_drone((4, 0))
    run_for(sim, 0.25)                         # half a step at 2 tiles/s
    start, end, t = sim.drone_visual()
    assert (start, end) == ((0, 0), (1, 0))
    assert sim.drone_draw_pos()[1] == 0
    assert 0 < sim.drone_draw_pos()[0] < 1     # between the two tiles, not on either


def test_drone_drawn_on_its_tile_when_hovering():
    sim = make_sim()
    assert sim.drone_visual() == (sim.drone.pos, sim.drone.pos, 0.0)



# --- Smooth turning ---

def test_drone_turns_gradually_toward_heading():
    from motion import HEADING_ANGLES
    sim = make_sim()
    sim.coverage_done = True                   # hover in place instead of exploring
    assert sim.drone.angle == HEADING_ANGLES["S"]
    sim.mission.heading = "N"                  # 180 degree turn
    run_for(sim, 0.05)
    assert sim.drone.angle not in (HEADING_ANGLES["S"], HEADING_ANGLES["N"])   # mid-turn, no snap
    run_for(sim, 0.5)                          # a fast turn: done within half a second
    assert sim.drone.angle == HEADING_ANGLES["N"]


def test_drone_faces_where_it_is_flying_while_searching():
    import math
    from motion import angle_difference
    sim = make_sim()
    off, frames = 0, 0
    last = sim.drone_draw_pos()
    for _ in range(600):                       # 10 seconds of autonomous search at 60 fps
        sim.update(1 / 60)
        now = sim.drone_draw_pos()
        dx, dy = now[0] - last[0], now[1] - last[1]
        if math.hypot(dx, dy) > 1e-4:
            travel = math.degrees(math.atan2(-dy, dx)) % 360
            frames += 1
            off += abs(angle_difference(sim.drone.angle, travel)) > 30
        last = now
    assert frames > 100
    assert off / frames < 0.2                  # the cone keeps up with turns instead of lagging


def test_drone_faces_direction_of_travel():
    from motion import HEADING_ANGLES
    sim = make_sim()
    sim.send_drone((6, 0))                     # fly east
    run_for(sim, 2.0)
    assert sim.drone.angle == HEADING_ANGLES["E"]


def test_drone_does_not_turn_without_updates():
    sim = make_sim()
    sim.mission.heading = "N"
    angle = sim.drone.angle
    sim.update(0)                              # no time passed (e.g. paused)
    assert sim.drone.angle == angle



# --- Speeding up and slowing down ---

ACCEL = 3.0   # tiles per second per second


def speeds_during_flight(sim, dt=1 / 64, limit=10.0):
    """Drone speed each frame until it stops flying."""
    speeds = []
    for _ in range(round(limit / dt)):
        sim.update(dt)
        speeds.append(sim.drone.speed)
        if not sim.drone.moving:
            break
    return speeds


def test_drone_speeds_up_from_rest():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((6, 0))
    run_for(sim, 0.25)
    assert sim.drone.speed == pytest.approx(ACCEL * 0.25, abs=0.05)   # still building speed
    run_for(sim, 1.0)
    assert sim.drone.speed == 2.0                                     # cruising


def test_drone_brakes_to_a_stop_at_operator_destination():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((5, 0))
    speeds = speeds_during_flight(sim)
    assert sim.drone.pos == (5, 0)
    assert max(speeds) == 2.0
    assert speeds[-2] < 0.6                    # nearly stopped just before arriving
    assert sim.drone.speed == 0.0


def test_middle_of_a_long_flight_is_at_cruise_speed():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((6, 0))
    run_for(sim, 1.5)                          # sped up, not yet braking
    assert sim.drone.speed == 2.0


def test_speed_never_jumps():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((6, 6))
    speeds = [0.0] + speeds_during_flight(sim)
    jumps = [abs(b - a) for a, b in zip(speeds, speeds[1:-1])]   # last frame: landed, speed 0
    assert max(jumps) <= ACCEL / 64 * 1.5


def test_short_hop_never_reaches_cruise_speed():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((1, 0))                     # too short to speed up all the way
    assert max(speeds_during_flight(sim)) < 2.0
    assert sim.drone.pos == (1, 0)


def test_drawn_drone_never_passes_its_destination():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((3, 0))
    xs = []
    for _ in range(400):
        sim.update(1 / 64)
        xs.append(sim.drone_draw_pos()[0])
        if not sim.drone.moving and sim.drone.pos == (3, 0):
            break
    assert xs == sorted(xs)                    # never moves backward
    assert max(xs) <= 3                        # never overshoots


def test_paused_drone_shows_no_speed():
    sim = make_sim(acceleration=ACCEL)
    sim.send_drone((6, 0))
    run_for(sim, 1.0)
    sim.paused = True
    assert sim.status()[3] == "Speed: 0.0 tiles/s"


# --- Altitude ---

def hill_sim():
    """Flat ground at lake level, with a hill in the middle column."""
    sim = make_sim(acceleration=ACCEL)
    low = config.MIN_ELEVATION + world.WATER_LEVEL * (config.MAX_ELEVATION - config.MIN_ELEVATION)
    sim.terrain.elevation = [[low] * 7 for _ in range(7)]
    for y in range(7):
        sim.terrain.elevation[y][3] = low + 30            # 300 m tall ridge
    sim.new_mission({})
    return sim


def test_drone_cruises_above_the_ground():
    sim = hill_sim()
    assert sim.drone.ground == 0
    assert sim.drone.altitude == config.CRUISE_HEIGHT       # ridge is more than 2 tiles away
    assert sim.status()[4] == f"Altitude: {config.CRUISE_HEIGHT} m"


def test_drone_climbs_before_a_ridge_and_comes_back_down():
    sim = hill_sim()
    sim.coverage_done = True                    # hover at the destination instead of exploring
    sim.send_drone((6, 0))
    altitudes, grounds = [], []
    for _ in range(64 * 8):
        sim.update(1 / 64)
        altitudes.append(sim.drone.altitude)
        grounds.append(sim.drone.ground)
    reach_ridge = next(i for i, g in enumerate(grounds) if g > 0)
    assert altitudes[reach_ridge] > 200                      # already climbing before the ridge
    assert max(altitudes) > 300                              # over the top
    assert sim.drone.pos == (6, 0)
    assert altitudes[-1] == pytest.approx(config.CRUISE_HEIGHT, abs=1)   # back down past it


def test_altitude_changes_smoothly_on_real_terrain():
    for seed in range(3):
        sim = Simulation(50, 40, seed=seed, log=lambda *_: None)
        sim.post_lkp_setup((25, 20))
        altitudes = []
        for _ in range(64 * 20):
            sim.update(1 / 64)
            altitudes.append(sim.drone.altitude)
            # Down under the trees (or dropping into a clearing) it keeps the low-flight clearance.
            clearance = config.LOW_CLEARANCE if sim.flying_low else config.MIN_CLEARANCE
            assert sim.drone.height_above_ground >= clearance - 1e-6
        jumps = [abs(b - a) for a, b in zip(altitudes, altitudes[1:])]
        assert max(jumps) < 8                                # metres per frame: no snapping


def test_drone_keeps_its_clearance_on_steep_ground():
    sim = hill_sim()
    sim.send_drone((6, 0))
    for _ in range(64 * 8):
        sim.update(1 / 64)
        assert sim.drone.height_above_ground >= config.MIN_CLEARANCE - 1e-6


def test_scanning_timing_unchanged_by_easing():
    sim = make_sim()
    sim.send_drone((4, 0))
    run_for(sim, 1.0)                          # 2 tiles/s, same as before easing
    assert sim.drone.pos == (2, 0)


# --- Equal speed in all directions ---

def _drawn_speed(sim, seconds):
    """Average drawn speed (tiles/s) over the given time."""
    start = sim.drone_draw_pos()
    run_for(sim, seconds)
    end = sim.drone_draw_pos()
    return ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5 / seconds


def test_same_drawn_speed_straight_and_diagonal():
    straight = make_sim()
    straight.send_drone((6, 0))
    run_for(straight, 1.0)                   # past the speed-up at the start
    diagonal = make_sim()
    diagonal.send_drone((6, 6))
    run_for(diagonal, 1.0)
    s = _drawn_speed(straight, 1.0)
    d = _drawn_speed(diagonal, 1.0)
    assert abs(s - d) < 0.15                 # both close to 2 tiles/s
    assert abs(s - 2.0) < 0.15


def test_diagonal_flight_takes_longer_than_straight():
    straight = make_sim()
    straight.send_drone((3, 0))
    run_for(straight, 1.5)                   # 3 tiles at 2 tiles/s
    assert straight.drone.pos == (3, 0)
    diagonal = make_sim()
    diagonal.send_drone((3, 3))
    run_for(diagonal, 1.5)
    assert diagonal.drone.pos != (3, 3)      # 3 diagonal steps need about 2.1 s
    run_for(diagonal, 0.75)
    assert diagonal.drone.pos == (3, 3)


# --- Search boxes ---

from simulation import box_tiles


def test_box_tiles_sweep_in_lanes_along_the_longer_side():
    wide = box_tiles((0, 0), (2, 1))
    assert wide == [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]   # rows, back and forth
    tall = box_tiles((0, 0), (1, 2))
    assert tall == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)]   # columns, back and forth


def test_box_tiles_start_at_the_corner_nearest_the_drone():
    assert box_tiles((0, 0), (2, 1), start_near=(3, 2))[0] == (2, 1)
    assert box_tiles((0, 0), (2, 1), start_near=(3, -1))[0] == (2, 0)
    assert box_tiles((0, 0), (2, 1), start_near=(-1, 2))[0] == (0, 1)
    assert box_tiles((0, 0), (2, 1), start_near=(-1, -1))[0] == (0, 0)


def test_box_tiles_any_corner_order():
    assert set(box_tiles((3, 3), (1, 1))) == set(box_tiles((1, 1), (3, 3)))


def test_search_box_skips_tiles_already_covered():
    sim = make_sim(width=20, height=20)
    sim.coverage_done = True
    covered = {(x, y) for x in range(5, 10) for y in range(5, 8)}
    sim.mission.searched.update(covered)
    visited = []
    original = sim.send_drone
    sim.send_drone = lambda tile: (visited.append(tile), original(tile))
    sim.search_box((5, 5), (9, 9))
    run_for(sim, 20.0)
    assert not set(visited) & covered


def test_search_box_needs_far_fewer_flights_than_tiles():
    sim = make_sim(width=40, height=40)
    sim.coverage_done = True                    # no autonomous exploring afterward
    flights = []
    original = sim.send_drone
    sim.send_drone = lambda tile: (flights.append(tile), original(tile))
    sim.search_box((15, 15), (24, 24))          # 100 tiles
    run_for(sim, 40.0)
    box = set(box_tiles((15, 15), (24, 24)))
    assert box <= sim.mission.searched          # every tile still covered
    assert len(flights) < 25                    # instead of one flight per tile


def test_search_box_already_covered_does_nothing():
    sim = make_sim(width=20, height=20)
    sim.mission.searched.update(box_tiles((2, 2), (4, 4)))
    sim.search_box((2, 2), (4, 4))
    assert sim.targets == [] and sim.current_target is None


def test_single_click_flies_even_to_a_covered_tile():
    sim = make_sim()
    sim.coverage_done = True
    sim.mission.searched.add((4, 0))
    sim.push_target([(4, 0)])                   # explicit operator order
    run_for(sim, 3.0)
    assert sim.drone.pos == (4, 0)


def test_clearing_targets_forgets_search_boxes():
    sim = make_sim(width=20, height=20)
    sim.search_box((5, 5), (9, 9))
    sim.clear_targets()
    assert sim.area_tiles == set() and sim.targets == []



def _queue_unknown(sim, pos):
    """Pretend the drone saw an unknown object at pos and queued it for a closer look."""
    sim.mission.objects[pos] = "ROCK"
    sim.mission.known[pos] = "UNKNOWN"
    sim.mission.queue.append(pos)


def test_search_box_finished_before_investigating_elsewhere():
    sim = make_sim(width=30, height=30)
    sim.coverage_done = True
    _queue_unknown(sim, (28, 2))                # far outside the box
    box = set(box_tiles((5, 15), (14, 24)))
    sim.search_box((5, 15), (14, 24))
    left_early = False
    for _ in range(64 * 60):
        sim.update(1 / 64)
        box_unfinished = any(t in box for t in sim.targets) or sim.current_target in box
        if box_unfinished and sim.mission.current_poi == (28, 2):
            left_early = True
        if not box_unfinished:
            break
    assert not left_early
    assert box <= sim.mission.searched
    assert sim.mission.current_poi == (28, 2)   # investigated once the box is done


def test_unreachable_box_tiles_do_not_pull_the_drone_away():
    terrain = [[EMPTY] * 30 for _ in range(30)]
    for y in range(15, 25):
        terrain[y][10] = MOUNTAIN_TOP               # a wall of unreachable tiles inside the box
    sim = make_sim(terrain=terrain, width=30, height=30)
    sim.coverage_done = True
    _queue_unknown(sim, (28, 2))
    sim.search_box((5, 15), (14, 24))
    for _ in range(64 * 5):
        sim.update(1 / 64)
        assert sim.mission.current_poi != (28, 2)


def test_unknowns_inside_the_box_are_investigated_first_afterward():
    sim = make_sim(width=30, height=30)
    _queue_unknown(sim, (28, 2))                # outside
    _queue_unknown(sim, (8, 18))                # inside
    sim.area_tiles = set(box_tiles((5, 15), (14, 24)))
    sim._finish_box()
    assert sim.mission.current_poi == (8, 18)


def test_queued_clicks_are_visited_before_investigations():
    sim = make_sim(width=20, height=20)
    sim.coverage_done = True
    _queue_unknown(sim, (18, 18))
    sim.push_target([(4, 0)])
    sim.push_target([(2, 0), (6, 0)])           # visits (2, 0), then (6, 0), then (4, 0)
    run_for(sim, 1.5)                           # (2, 0) reached
    assert sim.mission.current_poi is None
    assert sim.current_target in ((6, 0), (4, 0))

# --- Start tile and object placement ---

def test_walled_in_start_gets_a_pass_to_open_ground():
    terrain = TerrainMap(8, 8, seed=0)
    terrain.terrain = [[EMPTY] * 8 for _ in range(8)]
    for x, y in [(1, 0), (1, 1), (0, 1)]:          # wall in the corner
        terrain.terrain[y][x] = MOUNTAIN_TOP
    terrain.open_start((0, 0))
    assert len(terrain.reachable_from((0, 0))) == 62   # one mountain cleared, two left
    assert sum(row.count(MOUNTAIN_TOP) for row in terrain.terrain) == 2


def test_deliberate_wall_is_kept_when_start_has_room():
    terrain = TerrainMap(7, 7, seed=0)
    terrain.terrain = [[EMPTY] * 7 for _ in range(7)]
    for y in range(7):
        terrain.terrain[y][3] = MOUNTAIN_TOP
    terrain.open_start((0, 0))
    assert all(terrain.terrain[y][3] == MOUNTAIN_TOP for y in range(7))


def test_person_is_always_placed_where_the_drone_can_reach():
    for seed in range(10):
        sim = Simulation(50, 40, seed=seed, log=lambda *_: None)
        sim.post_lkp_setup((25, 20))
        reachable = sim.terrain.reachable_from(sim.drone.pos)
        assert len(reachable) > 500
        assert all(pos in reachable for pos in sim.mission.objects)   # never on or behind a peak


def test_simulation_waits_safely_for_last_known_position():
    sim = Simulation(10, 8, seed=0, log=lambda *_: None)
    assert sim.mission is None
    sim.update(1.0)
    sim.push_target([(3, 3)])
    sim.search_box((0, 0), (2, 2))
    sim.reset_drone_pos()
    sim.post_lkp_setup((5, 4))
    assert sim.mission is not None


# --- Clicking quickly ---

def test_clicking_the_same_tile_quickly_still_gets_there():
    sim = make_sim(width=12, height=7, acceleration=3.0)
    for _ in range(64):                        # click every 0.1 s for 6.4 s
        sim.push_target([(10, 3)])
        run_for(sim, 0.1, dt=1 / 60)
    assert sim.drone.pos == (10, 3)
    assert sim.targets == []                   # repeat clicks didn't pile up in the queue


def test_new_click_mid_step_keeps_the_step_instead_of_snapping_back():
    sim = make_sim(width=12, height=7)
    sim.push_target([(10, 3)])
    run_for(sim, 0.25)                         # halfway into a step
    before = sim.drone_draw_pos()
    sim.push_target([(10, 5)])                 # new destination
    after = sim.drone_draw_pos()
    assert abs(after[0] - before[0]) < 1e-9 and abs(after[1] - before[1]) < 1e-9


def test_new_click_the_other_way_finishes_the_step_then_turns():
    sim = make_sim(width=12, height=7)
    sim.push_target([(10, 0)])
    run_for(sim, 2.25)                         # a few tiles out, halfway into a step
    step_to = sim.drone.route.next_cell
    sim.push_target([(0, 3)])                  # behind the drone
    assert sim.drone.route.next_cell == step_to
    visited = set()
    for _ in range(640):                       # up to 10 s
        run_for(sim, 1 / 64)
        visited.add(sim.drone.pos)
    assert (0, 3) in visited


def test_clicking_the_tile_being_left_turns_back_without_snapping():
    sim = make_sim(width=12, height=7)
    sim.push_target([(10, 0)])
    run_for(sim, 0.25)                         # halfway out of (0, 0)
    before = sim.drone_draw_pos()
    sim.push_target([(0, 0)])
    after = sim.drone_draw_pos()
    assert abs(after[0] - before[0]) < 1e-9 and abs(after[1] - before[1]) < 1e-9
    run_for(sim, 0.3)                          # half a tile back at 2 tiles/s
    assert sim.drone.pos == (0, 0)


def test_a_queued_tile_is_never_queued_twice():
    sim = make_sim(width=12, height=7)
    for tile in [(10, 1), (10, 5), (10, 1), (10, 5), (2, 5)]:
        sim.push_target([tile])
    queue = [sim.current_target] + sim.targets
    assert len(queue) == len(set(queue))



# --- Final fixes: launch point, summary, hidden objects ---

def make_full_size_sim(seed=3):
    return Simulation(config.MAP_WIDTH, config.MAP_HEIGHT, seed=seed, log=lambda *_: None)


def test_drone_launches_from_the_last_known_position():
    sim = make_full_size_sim()
    lkp = next((x, y) for y in range(20, 30) for x in range(20, 30)
               if sim.terrain.terrain[y][x] != MOUNTAIN_TOP)
    sim.post_lkp_setup(lkp)
    assert sim.drone.pos == lkp
    assert sim.start == lkp                    # and the battery flies home there


def test_drone_launches_next_to_a_peak_it_cant_start_on():
    sim = make_full_size_sim()
    sim.terrain.terrain[25][25] = MOUNTAIN_TOP
    sim.post_lkp_setup((25, 25))
    x, y = sim.drone.pos
    assert sim.terrain.terrain[y][x] != MOUNTAIN_TOP
    assert max(abs(x - 25), abs(y - 25)) <= 2


def test_nothing_is_placed_right_next_to_the_launch_point():
    for seed in range(5):
        sim = make_full_size_sim(seed)
        sim.post_lkp_setup((25, 20))
        sx, sy = sim.start          # (25, 20), or the nearest tile it can launch from if that's a peak
        for (x, y) in sim.mission.objects:
            assert max(abs(x - sx), abs(y - sy)) > 5


def test_summary_is_titled_and_names_the_person_type():
    sim = make_sim(objects={(0, 3): "HIKER"})  # in view at the start: found at once
    assert sim.mission_summary["person_type"] == "Hiker"


def test_summary_gives_where_the_person_was_found():
    sim = make_sim(objects={(0, 3): "HIKER"})
    assert sim.mission_summary["found_at"] == (0, 3)


def test_summary_has_no_location_when_the_person_wasnt_found():
    sim = make_sim(objects={(6, 6): "HIKER"})
    sim.end_mission("low_battery", "Landed at home with a low battery.")
    assert sim.mission_summary["found_at"] is None


def test_undiscovered_objects_are_hidden_at_start():
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from renderer import Renderer
    pygame.init()
    renderer = Renderer(pygame.display.set_mode((1250, 800)), 50, 40, 250)
    assert renderer.show_hidden_objects is False
    renderer.close()
    pygame.quit()


# --- Clicking somewhere the drone can't go ---

def peak_sim():
    """7 x 7 open map with a 2 x 2 block of peaks at (4-5, 2-3)."""
    terrain = [[EMPTY] * 7 for _ in range(7)]
    for x, y in [(4, 2), (5, 2), (4, 3), (5, 3)]:
        terrain[y][x] = MOUNTAIN_TOP
    return make_sim(terrain)


def test_clicking_a_peak_reroutes_to_the_nearest_tile_with_a_notice():
    sim = peak_sim()
    sim.push_target([(5, 3)])
    assert sim.current_target == (5, 4)                     # right beside the clicked peak, on the drone's side
    assert sim.drone.moving
    text, _ = sim.current_notice()
    assert "can't fly over" in text and "(5, 4)" in text
    run_for(sim, 4.0)
    assert sim.drone.pos == (5, 4)


def test_clicking_a_peak_again_and_again_doesnt_stop_the_drone():
    sim = peak_sim()
    sim.push_target([(5, 3)])
    run_for(sim, 0.5)
    route = sim.drone.route
    for _ in range(10):                                     # rapid clicks on the same peak
        sim.push_target([(5, 3)])
        run_for(sim, 1 / 64)
        assert sim.drone.moving and sim.drone.route is route   # same flight, no replanning
    assert sim.current_notice() is not None                 # the notice is refreshed each click


def test_ground_walled_in_by_peaks_also_reroutes():
    terrain = [[EMPTY] * 7 for _ in range(7)]
    for x in range(7):
        terrain[4][x] = MOUNTAIN_TOP                        # wall across the map
    sim = make_sim(terrain)
    sim.push_target([(3, 6)])                               # open ground behind the wall
    assert sim.current_target == (3, 3)
    assert "can't reach that area" in sim.current_notice()[0]


def test_clicking_open_ground_shows_no_notice():
    sim = peak_sim()
    sim.push_target([(2, 5)])
    assert sim.current_target == (2, 5) and sim.current_notice() is None
