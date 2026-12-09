"""
Tests for the drone battery: drain, the automatic return home, and how
the battery ends a mission.
"""

import pytest

from battery import Battery, flight_cost, routes_home
from config import MOVE_DRAIN, CLIMB_DRAIN, RETURN_RESERVE
from grid import Grid
from simulation import (Simulation, OUTCOME_FOUND, OUTCOME_LOW_BATTERY,
                        OUTCOME_BATTERY_DEPLETED, OUTCOME_ABORTED)
from target_identifier import EMPTY


def make_sim(objects=None, width=12, height=12, capacity=360.0):
    """Flat open map, full speed instantly (2 tiles/s), no console output."""
    sim = Simulation(width, height, speed=2.0, seed=0, log=lambda *_: None,
                     acceleration=None, battery_capacity=capacity)
    sim.terrain.terrain = [[EMPTY] * width for _ in range(height)]
    sim.terrain.elevation = [[0] * width for _ in range(height)]
    sim.new_mission(objects if objects is not None else {})
    return sim


def run_for(sim, seconds, dt=1 / 64):
    for _ in range(round(seconds / dt)):
        sim.update(dt)


def head_home_now(sim):
    """Set the charge to exactly what the trip home needs, then step once."""
    sim.battery.charge = sim.battery.needed_to_return(sim.tiles_home(), sim.climb_home(), sim.speed)
    run_for(sim, 1 / 64)


# --- Battery on its own ---

def test_hovering_uses_one_second_of_charge_per_second():
    b = Battery(100)
    b.drain(10, speed_fraction=0, climb=0)
    assert b.charge == pytest.approx(90)
    assert b.percent == pytest.approx(90)


def test_flying_and_climbing_use_more():
    fly, climb = Battery(100), Battery(100)
    fly.drain(1, 1, 0)
    climb.drain(1, 0, 50)
    assert fly.charge == pytest.approx(100 - (1 + MOVE_DRAIN))
    assert climb.charge == pytest.approx(100 - 1 - 50 * CLIMB_DRAIN)


def test_descending_is_free_and_charge_never_goes_negative():
    b = Battery(10)
    b.drain(1, 0, -500)
    assert b.charge == pytest.approx(9)
    b.drain(100, 1, 0)
    assert b.charge == 0 and b.empty


def test_must_return_once_charge_only_covers_the_trip_home():
    b = Battery(100)
    needed = b.needed_to_return(tiles_home=10, climb_home=0, speed=2)
    assert needed > flight_cost(10, 2) + RETURN_RESERVE * 100   # includes a safety margin
    b.charge = needed + 1
    assert not b.must_return(10, 0, 2)
    b.charge = needed
    assert b.must_return(10, 0, 2)
    assert b.needed_to_return(10, 200, 2) > needed               # climbing on the way costs more


# --- Distance home ---

def test_routes_home_on_an_open_map():
    routes = routes_home(Grid(5, 5, obstacle_ratio=0.0), (0, 0))
    assert routes[(0, 0)] == (0.0, 0.0)
    assert routes[(4, 0)][0] == 4
    assert routes[(3, 3)][0] == 3          # diagonals count as one step by default


def test_routes_home_go_around_walls():
    grid = Grid(5, 5, obstacle_ratio=0.0)
    for y in range(4):
        grid.grid[y][2] = 1                # wall with a gap at the bottom
    routes = routes_home(grid, (0, 0))
    assert routes[(4, 0)][0] > 4           # has to detour through the gap
    assert (2, 0) not in routes            # walls are not reachable


def test_routes_home_count_only_climbing_toward_home():
    heights = {(0, 0): 100, (1, 0): 50, (2, 0): 0}   # home is uphill
    grid = Grid(3, 1, obstacle_ratio=0.0)
    routes = routes_home(grid, (0, 0), altitude=lambda t: heights[t])
    assert routes[(2, 0)][1] == 100        # 0 -> 50 -> 100 on the way home
    downhill = routes_home(grid, (2, 0), altitude=lambda t: heights[t])
    assert downhill[(0, 0)][1] == 0        # home is downhill: no climbing


# --- Battery in the simulation ---

def test_battery_drains_during_a_mission():
    sim = make_sim()
    assert sim.battery.percent == 100
    run_for(sim, 5)
    assert sim.battery.percent < 100
    assert sim.status()[-1].startswith("Battery: ")


def test_no_drain_without_updates():
    sim = make_sim()
    charge = sim.battery.charge
    sim.update(0)                          # paused frames don't call update at all
    assert sim.battery.charge == charge


def test_low_battery_flies_home_and_lands():
    sim = make_sim(capacity=40.0)
    run_for(sim, 200)
    assert sim.outcome == OUTCOME_LOW_BATTERY
    assert sim.drone.pos == sim.start
    assert 0 < sim.battery.percent < 100 * RETURN_RESERVE + 5   # landed with the reserve left
    assert sim.status()[0] == "Landed: low battery"


def test_drone_heads_home_when_charge_just_covers_the_trip():
    sim = make_sim()
    sim.send_drone((10, 10))
    run_for(sim, 4)                        # well away from home
    assert not sim.returning_home
    head_home_now(sim)
    assert sim.returning_home
    assert sim.drone.route.goal == sim.start
    assert sim.status()[0] == "Returning home"


def test_operator_orders_ignored_while_returning_home():
    sim = make_sim()
    sim.send_drone((10, 10))
    run_for(sim, 4)
    head_home_now(sim)
    sim.push_target([(11, 0)])
    sim.search_box((5, 5), (8, 8))
    assert sim.drone.route.goal == sim.start
    assert sim.targets == []


def test_battery_empty_in_the_air_ends_the_mission():
    sim = make_sim()
    sim.send_drone((10, 10))
    run_for(sim, 2)
    sim.returning_home = True              # already heading home...
    sim.battery.charge = 0.001             # ...but the charge runs out
    run_for(sim, 1 / 64)
    assert sim.outcome == OUTCOME_BATTERY_DEPLETED
    assert not sim.drone.moving
    pos = sim.drone.pos
    run_for(sim, 2)
    assert sim.drone.pos == pos            # nothing moves after it goes down


def test_battery_keeps_draining_after_the_person_is_found():
    sim = make_sim(objects={(0, 3): "PERSON"})   # in view at the start
    assert sim.outcome == OUTCOME_FOUND
    charge = sim.battery.charge
    run_for(sim, 5)
    assert sim.battery.charge == charge            # summary freezes the drone and battery
    assert sim.mission_summary is not None
    assert sim.outcome == OUTCOME_FOUND


def test_success_mission_summary_is_captured():
    sim = make_sim(objects={(0, 3): "PERSON"})
    sim.update(2.0)

    assert sim.mission_summary is not None
    assert sim.mission_summary["result"] == "MISSION SUCCESS"
    assert sim.mission_summary["time_elapsed"] == 0.0
    assert sim.mission_summary["tiles_checked"] == len(sim.mission.searched)
    assert sim.mission_summary["percent_tiles_scanned"] == round(sim.mission.percent_searched, 1)
    assert sim.mission_summary["battery_consumed"] >= 0.0
    assert sim.mission_summary["traveled_path"] == [(0, 0)]


def test_success_summary_freezes_drone_and_preserves_full_traveled_path():
    sim = make_sim(objects={(3, 0): "PERSON"})
    sim.send_drone((3, 0))
    run_for(sim, 3)

    assert sim.outcome == OUTCOME_FOUND
    assert sim.mission_summary is not None
    assert sim.mission_summary["traveled_path"][0] == (0, 0)
    assert sim.mission_summary["traveled_path"][-1] == sim.drone.pos
    pos = sim.drone.pos
    route = sim.drone.route
    sim.push_target([(6, 6)])
    run_for(sim, 5)
    assert sim.drone.pos == pos
    assert sim.drone.route is route


def test_failure_mission_summary_is_captured():
    sim = make_sim(capacity=40.0)
    sim.end_mission(OUTCOME_LOW_BATTERY, "Test mission failure")

    assert sim.mission_summary is not None
    assert sim.mission_summary["result"] == "MISSION FAILURE"
    assert sim.mission_summary["reason"] == "battery died"
    assert sim.mission_summary["tiles_checked"] == len(sim.mission.searched)


def test_aborted_mission_summary_records_reason_and_freezes_drone():
    sim = make_sim()
    sim.send_drone((10, 10))
    run_for(sim, 1)

    sim.end_mission(OUTCOME_ABORTED, "Mission aborted.")
    pos = sim.drone.pos
    run_for(sim, 2)

    assert sim.outcome == OUTCOME_ABORTED
    assert sim.mission_summary["result"] == "MISSION FAILURE"
    assert sim.mission_summary["reason"] == "mission aborted"
    assert sim.drone.pos == pos
    assert sim.drone.route is None


def test_after_finding_the_person_a_low_battery_flies_home_and_lands():
    sim = make_sim(objects={(9, 9): "PERSON"})
    sim.send_drone((9, 9))
    run_for(sim, 20)
    assert sim.outcome == OUTCOME_FOUND
    assert sim.mission_summary is not None
    head_home_now(sim)
    assert not sim.returning_home
    run_for(sim, 30)
    assert not sim.landed
    assert sim.outcome == OUTCOME_FOUND
    pos = sim.drone.pos
    run_for(sim, 5)
    assert sim.drone.pos == pos


def test_reset_while_returning_home_lands_the_drone():
    sim = make_sim()
    sim.send_drone((10, 10))
    run_for(sim, 4)
    head_home_now(sim)
    sim.reset_drone_pos()
    assert sim.outcome == OUTCOME_LOW_BATTERY
    assert sim.drone.pos == sim.start


def test_new_mission_starts_with_a_full_battery():
    sim = make_sim(capacity=40.0)
    run_for(sim, 200)
    assert sim.outcome == OUTCOME_LOW_BATTERY
    sim.new_mission({})
    assert sim.battery.percent == 100
    assert sim.outcome is None and not sim.returning_home


# --- Time remaining ---

def test_time_left_follows_the_recent_drain_rate():
    b = Battery(100)
    for _ in range(300):
        b.drain(0.1, 1, 0)                 # 30 s of cruising
    assert b.seconds_left() == pytest.approx(b.charge / (1 + MOVE_DRAIN), rel=0.01)
    for _ in range(300):
        b.drain(0.1, 0, 0)                 # then 30 s of hovering: lasts longer
    assert b.seconds_left() > b.charge / (1 + MOVE_DRAIN)


def test_status_shows_charge_and_time_remaining():
    sim = make_sim()
    run_for(sim, 2)
    assert sim.status()[-1].startswith("Battery: ")
    assert "remaining" in sim.status()[-1]

def test_time_remaining_rounds_down_to_whole_minutes():
    sim = make_sim()
    sim.battery.charge = 0.6 * sim.battery.capacity   # 216 s (3.6 min) at the hover rate
    sim.battery.rate = 1.0
    assert sim.status()[-1].endswith("3 min remaining")  # not "4 min"
    sim.battery.charge = 45.7
    assert sim.status()[-1].endswith("under 1 min remaining")

def test_status_says_returning_home_and_landed():
    sim = make_sim()
    sim.send_drone((10, 10))
    run_for(sim, 4)
    head_home_now(sim)
    assert sim.status()[-1].endswith("returning home")
    run_for(sim, 30)
    assert sim.status()[-1].endswith("landed")
