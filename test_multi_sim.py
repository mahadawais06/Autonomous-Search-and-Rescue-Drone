"""Several simulations at once: isolation, cloning, experiments, comparison and export."""

import csv

import numpy as np
import pytest

from sim_config import Scenario, SimConfig
from sim_manager import SimulationManager, EXPERIMENTS


def ready_entry(manager, seed=7, **config):
    entry = manager.create(Scenario(seed=seed, width=40, height=30, lkp=(20, 15)), SimConfig(**config))
    assert entry.sim.mission is not None
    return entry


def person(sim):
    return sorted(t for t, kind in sim.mission.objects.items() if kind == "PERSON")


def test_simulations_share_no_mutable_state():
    m = SimulationManager()
    a = ready_entry(m)
    b = m.clone(a)
    sa, sb = a.sim, b.sim
    assert sa.terrain is not sb.terrain
    assert sa.terrain.terrain is not sb.terrain.terrain and sa.terrain.elevation is not sb.terrain.elevation
    assert sa.belief is not sb.belief and sa.belief.weight is not sb.belief.weight
    assert sa.config is not sb.config
    assert sa.dialogue is not sb.dialogue and sa.strategy is not sb.strategy
    assert sa.rng is not sb.rng and sa.detect_rng is not sb.detect_rng
    assert sa.grid is not sb.grid and sa.battery is not sb.battery
    assert sa.mission is not sb.mission and sa.mission.objects is not sb.mission.objects


def test_changing_one_simulation_leaves_the_other_alone():
    m = SimulationManager()
    a = ready_entry(m)
    b = m.clone(a)
    before = (b.sim.belief.p.copy(), b.sim.terrain.blocked_mask().copy(), b.sim.config.copy(), len(b.sim.dialogue))
    a.sim.exclude_area(a.sim.tool_tiles((5, 5), 3))
    a.sim.boost_area(a.sim.tool_tiles((30, 20), 2), 10)
    a.sim.set_max_altitude(250)
    a.sim.set_strategy("spiral")
    m.set_paused(a, False)
    m.step(5.0)
    assert np.array_equal(b.sim.belief.p, before[0])
    assert np.array_equal(b.sim.terrain.blocked_mask(), before[1])
    assert b.sim.config == before[2]
    assert len(b.sim.dialogue) == before[3]
    assert b.sim.elapsed == 0 and b.sim.traveled_path == a.sim.traveled_path[:len(b.sim.traveled_path)]


def test_clone_faces_the_same_search():
    m = SimulationManager()
    a = ready_entry(m)
    b = m.clone(a, strategy="lawnmower")
    assert person(a.sim) == person(b.sim)
    assert a.sim.lkp == b.sim.lkp and a.sim.start == b.sim.start
    assert a.sim.terrain.terrain == b.sim.terrain.terrain
    assert b.sim.config.strategy == "lawnmower" and a.sim.config.strategy == "probability"
    assert b.paused and b.sim.elapsed == 0


def test_identical_clones_run_identically():
    m = SimulationManager()
    a = ready_entry(m)
    b = m.clone(a)
    for e in (a, b):
        m.set_paused(e, False)
    for _ in range(40):
        m.step(0.5)
    assert a.sim.traveled_path == b.sim.traveled_path
    assert a.sim.metrics() == b.sim.metrics()


def test_clone_copies_guidance_only_when_asked():
    m = SimulationManager()
    a = ready_entry(m)
    a.sim.exclude_area(a.sim.tool_tiles((5, 5), 2))
    with_g = m.clone(a)
    without = m.clone(a, copy_guidance=False)
    assert with_g.sim.belief.excluded[5, 5] and not without.sim.belief.excluded[5, 5]


@pytest.mark.parametrize("kind", list(EXPERIMENTS))
def test_experiments_vary_one_setting(kind):
    m = SimulationManager()
    a = ready_entry(m)
    made = m.experiment(a, kind)
    assert len(made) == len(EXPERIMENTS[kind][2])
    for e in made:
        assert person(e.sim) == person(a.sim)
        assert e.note
    if kind == "strategy":
        assert {e.sim.config.strategy for e in made} == {"probability", "lawnmower", "spiral"}
    if kind == "ceiling":
        assert sorted(e.sim.config.max_altitude for e in made) == [200.0, 300.0, 400.0]


def test_reset_starts_the_same_scenario_over():
    m = SimulationManager()
    a = ready_entry(m)
    m.set_paused(a, False)
    m.step(10)
    path = person(a.sim)
    m.reset(a)
    assert a.paused and a.sim.elapsed == 0 and person(a.sim) == path


def test_paused_simulations_do_not_move_and_speed_scales():
    m = SimulationManager()
    a = ready_entry(m)
    b = m.clone(a)
    m.set_paused(a, False)
    a.speed = 4
    m.step(1.0)
    assert a.sim.elapsed == pytest.approx(4.0) and b.sim.elapsed == 0


def test_run_to_end_and_compare(tmp_path):
    m = SimulationManager()
    a = ready_entry(m, battery_capacity=120)
    made = m.experiment(a, "strategy")
    for e in m.entries:
        m.set_paused(e, False)
    for _ in range(2000):
        if m.run_to_end(budget=0.05, max_seconds=300):
            break
    rows = m.comparison()
    assert len(rows) == 4
    for row in rows:
        assert row["state"] not in ("Running", "Ready")
        assert 0 <= row["probability_cleared"] <= 100 and row["collisions_prevented"] == 0
    path = m.export_csv(str(tmp_path / "out.csv"))
    with open(path) as f:
        read = list(csv.DictReader(f))
    assert [r["name"] for r in read] == [r["name"] for r in rows]
    assert "time_to_find" in read[0] and "replans" in read[0]


def test_remove():
    m = SimulationManager()
    a = ready_entry(m)
    b = m.clone(a)
    m.remove(a)
    assert m.entries == [b]
