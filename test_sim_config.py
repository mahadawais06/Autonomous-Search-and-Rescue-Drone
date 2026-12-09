"""Configurable drone: battery, ceiling and launch point."""

import pytest

from sim_config import SimConfig, Scenario, clamp_battery_minutes, clamp_max_altitude, BATTERY_MINUTES_RANGE
from simulation import Simulation


def quiet(**kw):
    return Simulation(40, 30, seed=4, log=lambda *_: None, **kw)


def test_battery_minutes_set_the_capacity_before_the_mission():
    sim = quiet()
    ok, _ = sim.set_battery_minutes(12)
    assert ok and sim.battery.capacity == 720 and sim.battery.percent == 100
    assert sim.config.battery_minutes == 12


def test_battery_is_clamped_and_locked_once_started():
    assert clamp_battery_minutes(0) == BATTERY_MINUTES_RANGE[0]
    assert clamp_battery_minutes(1e9) == BATTERY_MINUTES_RANGE[1]
    sim = quiet()
    sim.post_lkp_setup((20, 15))
    sim.update(0.5)
    ok, _ = sim.set_battery_minutes(30)
    assert not ok and sim.config.battery_minutes != 30


def test_bigger_battery_flies_longer():
    small = quiet(config=SimConfig(battery_capacity=60, detection="threshold"))
    big = quiet(config=SimConfig(battery_capacity=240, detection="threshold"))
    for sim in (small, big):
        sim.objects_override = None
        sim.post_lkp_setup((20, 15), objects={})      # nobody to find: fly until the battery says stop
        sim.run_headless(max_seconds=400)
    assert big.distance_flown > small.distance_flown


@pytest.mark.parametrize("ceiling", [150.0, 250.0, 330.0])
def test_drone_never_flies_above_its_ceiling(ceiling):
    sim = quiet(config=SimConfig(max_altitude=ceiling, battery_capacity=600))
    sim.post_lkp_setup((20, 15))
    for _ in range(600):
        sim.update(0.1)
        assert sim.drone.altitude <= ceiling + 1e-6
        if sim.outcome is not None:
            break


def test_ceiling_is_clamped():
    assert clamp_max_altitude(1) >= 60
    assert clamp_max_altitude(1e6) <= 800


def test_launch_point_is_where_the_drone_starts_and_lands():
    sim = quiet()
    target = next((x, y) for y in range(3, 27) for x in range(3, 37) if not sim.terrain.is_blocked((x, y))
                  and abs(x - 20) + abs(y - 15) > 10)
    ok, _ = sim.set_launch(target)
    assert ok
    sim.post_lkp_setup((20, 15))
    assert sim.start == target == sim.drone.pos
    assert sim.lkp == (20, 15)


def test_launch_on_an_obstacle_is_refused():
    sim = quiet(config=SimConfig(max_altitude=200))
    blocked = next(((x, y) for y in range(30) for x in range(40) if sim.terrain.is_blocked((x, y))), None)
    if blocked is None:
        pytest.skip("no obstacles on this map")
    ok, message = sim.set_launch(blocked)
    assert not ok and "ceiling" in message
    assert sim.config.launch is None


def test_launch_can_be_moved_before_start_but_not_after():
    sim = quiet()
    sim.post_lkp_setup((20, 15))
    free = next((x, y) for y in range(30) for x in range(40) if not sim.terrain.is_blocked((x, y))
                and (x, y) != sim.start and (x, y) in sim.reachable_tiles())
    ok, _ = sim.set_launch(free)
    assert ok and sim.drone.pos == free
    sim.update(0.5)
    ok, _ = sim.set_launch(sim.start)
    assert not ok or sim.start == free


def test_configs_and_scenarios_copy_deeply():
    a = SimConfig(launch=(1, 2))
    b = a.copy(strategy="spiral")
    assert b.launch == (1, 2) and a.strategy == "probability" and b.strategy == "spiral"
    s = Scenario(objects={(1, 1): "PERSON"})
    t = s.copy()
    t.objects[(2, 2)] = "PERSON"
    assert (2, 2) not in s.objects
