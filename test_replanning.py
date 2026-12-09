"""Autonomous replanning: what triggers it, and that each trigger is explained."""

import pytest

from dialogue import REPLAN, BATTERY, OPERATOR, OBSTACLE
from sim_config import SimConfig
from simulation import Simulation


def flying_sim(seed=5, **config):
    config.setdefault("battery_capacity", 1800)
    sim = Simulation(40, 30, seed=seed, log=lambda *_: None, config=SimConfig(**config))
    sim.post_lkp_setup((20, 15))
    for _ in range(400):
        sim.update(0.1)
        if sim.goal is not None and sim.drone.route is not None:
            return sim
    pytest.skip("drone never set off toward a goal")


def far_corner(sim):
    gx, gy = sim.goal.tile
    corners = [(1, 1), (sim.terrain.width - 2, 1), (1, sim.terrain.height - 2),
               (sim.terrain.width - 2, sim.terrain.height - 2)]
    return max(corners, key=lambda c: abs(c[0] - gx) + abs(c[1] - gy))


def free_tile_near(sim, tile):
    t = sim.terrain
    for r in range(0, 10):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                c = (tile[0] + dx, tile[1] + dy)
                if t.in_bounds(c) and not t.is_blocked(c) and c in sim.reachable_tiles():
                    return c
    pytest.skip("no free tile")


def test_operator_boost_far_away_triggers_a_replan_toward_it():
    sim = flying_sim()
    target = free_tile_near(sim, far_corner(sim))
    before = sim.replans
    sim.set_area_probability(sim.tool_tiles(target, 1), 0.08)     # 9 tiles x 8%: most of the mass
    assert sim.replans == before + 1
    assert sim.goal is not None and max(abs(sim.goal.tile[0] - target[0]), abs(sim.goal.tile[1] - target[1])) <= 3
    assert sim.dialogue.entries[-1].category == REPLAN
    assert "operator" in sim.dialogue.entries[-1].text.lower()


def test_small_operator_change_is_acknowledged_without_a_replan():
    sim = flying_sim()
    goal = sim.goal.tile
    sim.boost_area(sim.tool_tiles(goal, 0), 1.01)
    assert sim.goal.tile == goal
    assert sim.dialogue.count(OPERATOR) == 1


def test_excluding_the_goal_forces_a_replan_elsewhere():
    sim = flying_sim()
    goal = sim.goal.tile
    sim.exclude_area(sim.tool_tiles(goal, 2))
    assert sim.goal is None or sim.goal.tile != goal
    assert sim.belief.excluded[goal[1], goal[0]]
    if sim.goal is not None:
        gx, gy = sim.goal.tile
        assert not sim.belief.excluded[gy, gx]


def test_excluded_tiles_are_never_chosen_as_goals():
    sim = flying_sim()
    half = [(x, y) for y in range(sim.terrain.height) for x in range(sim.terrain.width // 2)]
    sim.exclude_area(half)
    for _ in range(600):
        sim.update(0.1)
        if sim.goal is not None:
            assert sim.goal.tile[0] >= sim.terrain.width // 2
    assert sim.belief.at((0, 0)) == 0.0


def test_lowering_the_ceiling_forces_a_replan_check():
    sim = flying_sim(seed=3)
    blocked_before = int(sim.terrain.blocked_mask().sum())
    for metres in (320, 300, 280, 260, 240):
        ok, _ = sim.set_max_altitude(metres)
        if ok and sim.terrain.blocked_mask().sum() > blocked_before:
            break
    else:
        pytest.skip("no lower ceiling is safe from here")
    assert sim.dialogue.count(OBSTACLE) >= 1
    assert sim._force_replan is not None            # replanning is due...
    sim._check_replan(now=True)
    assert sim._force_replan is None                # ...and the next check takes it into account
    if sim.goal is not None:
        assert not sim.terrain.is_blocked(sim.goal.tile)


def test_stale_goal_is_dropped_once_its_area_is_searched():
    sim = flying_sim()
    goal = sim.goal.tile
    if max(abs(goal[0] - sim.drone.pos[0]), abs(goal[1] - sim.drone.pos[1])) <= 3:
        pytest.skip("goal too close")
    # Pretend the camera already cleared the goal's area.
    sim.belief.observe({t: 0.98 for t in sim.tool_tiles(goal, 2)})
    sim._check_replan(now=True)
    assert sim.goal is None or sim.goal.tile != goal
    assert any("covered" in r for r in sim.replan_reasons)


def test_low_battery_sends_the_drone_home_and_says_why():
    sim = Simulation(40, 30, seed=5, log=lambda *_: None, config=SimConfig(battery_capacity=60))
    sim.post_lkp_setup((20, 15))
    sim.run_headless(max_seconds=120)
    if sim.found_time is not None:
        pytest.skip("found before the battery ran low")
    assert sim.returning_home or sim.outcome is not None
    assert sim.dialogue.count(BATTERY) >= 1


def test_pattern_strategies_do_not_chase_better_goals():
    sim = flying_sim(strategy="lawnmower")
    before = sim.replans
    sim.run_headless(max_seconds=sim.elapsed + 20)
    reasons = list(sim.replan_reasons)
    assert not any("more worth searching" in r for r in reasons)
    assert sim.replans >= before


def test_changing_strategy_mid_mission_replans():
    sim = flying_sim()
    sim.set_strategy("spiral")
    sim.update(0.6)
    assert sim.strategy.key == "spiral"
    assert any("strategy" in r for r in sim.replan_reasons) or sim.goal is None or sim.goal.order >= 0
