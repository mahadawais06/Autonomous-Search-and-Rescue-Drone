"""The drone's internal dialogue: timestamped, categorized, rate-limited, tied to real events."""

from dialogue import Dialogue, Thought, PLAN, REPLAN, OPERATOR, FOUND, MAX_ENTRIES
from sim_config import SimConfig
from simulation import Simulation


def test_stamp_is_minutes_and_seconds():
    assert Thought(75.4, PLAN, "x").stamp == "1:15"


def test_cooldown_per_key():
    d = Dialogue()
    assert d.say(0, PLAN, "a", key="k", cooldown=10)
    assert not d.say(5, PLAN, "b", key="k", cooldown=10)
    assert d.say(11, PLAN, "c", key="k", cooldown=10)
    assert [e.text for e in d.entries] == ["a", "c"]


def test_keeps_at_most_max_entries():
    d = Dialogue()
    for i in range(MAX_ENTRIES + 20):
        d.say(i, PLAN, str(i))
    assert len(d) == MAX_ENTRIES and d.entries[-1].text == str(MAX_ENTRIES + 19)


def test_a_mission_explains_itself():
    sim = Simulation(40, 30, seed=5, log=lambda *_: None)
    sim.post_lkp_setup((20, 15))
    assert sim.dialogue.entries, "mission ready note"
    sim.run_headless(max_seconds=60)
    assert sim.dialogue.count(PLAN) > 0
    times = [e.time for e in sim.dialogue.entries]
    assert times == sorted(times)


def test_operator_input_and_replans_are_noted():
    sim = Simulation(40, 30, seed=5, log=lambda *_: None)
    sim.post_lkp_setup((20, 15))
    sim.run_headless(max_seconds=10)
    sim.boost_area(sim.tool_tiles((2, 2), 2), 50.0)
    assert sim.dialogue.count(OPERATOR) == 1
    assert sim.dialogue.entries[-1].category in (REPLAN, PLAN)


def test_finding_the_person_is_noted():
    sim = Simulation(40, 30, seed=2, log=lambda *_: None, config=SimConfig(battery_capacity=3600))
    sim.post_lkp_setup((20, 15))
    sim.run_headless(max_seconds=900)
    if sim.found_time is not None:
        assert sim.dialogue.count(FOUND) >= 1
