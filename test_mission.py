from target_identifier import EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP
from mission import Mission


def make_empty_grid(width=7, height=7):
    return [[EMPTY for _ in range(width)] for _ in range(height)]


# --- Heading and scanning ---

def test_on_move_updates_heading():
    m = Mission(make_empty_grid(), {}, heading="N")
    m.on_move((2, 2), (3, 3))       # diagonal down-right
    assert m.heading == "SE"


def test_look_at_start_finds_person_in_view():
    m = Mission(make_empty_grid(), {(3, 2): "PERSON"}, heading="S")
    assert m.look((3, 0)) == ("found", (3, 2))
    assert m.found == (3, 2)


def test_person_in_clear_view_is_found():
    m = Mission(make_empty_grid(), {(3, 3): "PERSON"})
    action = m.on_move((3, 0), (3, 1))
    assert action == ("found", (3, 3))
    assert m.found == (3, 3)


def test_nothing_happens_after_person_found():
    m = Mission(make_empty_grid(), {(3, 3): "PERSON", (2, 4): "ANIMAL"})
    m.on_move((3, 0), (3, 1))
    assert m.on_move((3, 1), (3, 2)) is None
    assert m.on_arrival((3, 2)) is None


def test_identified_animal_is_ignored():
    m = Mission(make_empty_grid(), {(3, 3): "ANIMAL"})
    assert m.on_move((3, 0), (3, 1)) is None
    assert m.known[(3, 3)] == "ANIMAL"
    assert m.queue == []


# --- Investigating unknowns ---

def test_unknown_object_starts_investigation():
    grid = make_empty_grid()
    grid[2][3] = TREE                       # blocks part of the view
    m = Mission(grid, {(3, 3): "PERSON"})
    action = m.on_move((3, 0), (3, 1))
    assert action == ("investigate", (3, 3))
    assert m.current_poi == (3, 3)
    assert m.known[(3, 3)] == "UNKNOWN"


def test_second_unknown_is_queued_not_started():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ANIMAL", (2, 3): "ROCK"})
    action = m.on_move((3, 0), (3, 1))
    assert action[0] == "investigate"
    assert len(m.queue) == 1


def test_arrival_at_animal_clears_it():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ANIMAL"})
    m.on_move((3, 0), (3, 1))
    action = m.on_arrival((3, 3))
    assert action == ("cleared", (3, 3), "ANIMAL")
    assert (3, 3) in m.investigated
    assert m.current_poi is None


def test_arrival_at_person_finds_them():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "PERSON"})
    m.on_move((3, 0), (3, 1))
    assert m.on_arrival((3, 3)) == ("found", (3, 3))
    assert m.found == (3, 3)


def test_start_next_after_clearing():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ANIMAL", (2, 3): "ROCK"})
    first = m.on_move((3, 0), (3, 1))[1]
    m.on_arrival(first)
    action = m.start_next()
    assert action[0] == "investigate"
    assert action[1] != first


def test_poi_identified_on_the_way_is_cleared():
    grid = make_empty_grid()
    grid[1][3] = TREE
    m = Mission(grid, {(3, 3): "ANIMAL"}, heading="S")
    # From (3, 0) the tree at (3, 1) blocks part of the view
    assert m.look((3, 0)) == ("investigate", (3, 3))
    # After moving past the tree, the view is clear
    action = m.on_move((3, 0), (3, 1))
    assert action == ("cleared", (3, 3), "ANIMAL")
    assert m.current_poi is None


def test_investigated_poi_is_not_queued_again():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ANIMAL"})
    m.on_move((3, 0), (3, 1))
    m.on_arrival((3, 3))
    # Seen again as UNKNOWN from the same spot later
    assert m.on_move((3, 0), (3, 1)) is None
    assert m.queue == []


# --- Operator commands ---

def test_operator_target_pauses_investigation():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK"})
    m.operator_go((6, 6))
    assert m.on_move((3, 0), (3, 1)) is None      # queued, not started
    assert m.queue == [(3, 3)]
    assert m.on_arrival((6, 6)) == ("investigate", (3, 3))


def test_operator_go_puts_current_poi_back_in_queue():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK"})
    m.on_move((3, 0), (3, 1))
    assert m.current_poi == (3, 3)
    m.operator_go((0, 6))
    assert m.current_poi is None
    assert m.queue[0] == (3, 3)


def test_operator_failed_resumes_queue():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK"})
    m.operator_go((6, 6))
    m.on_move((3, 0), (3, 1))
    assert m.operator_failed() == ("investigate", (3, 3))


def test_unreachable_poi_is_skipped():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK", (2, 3): "ANIMAL"})
    first = m.on_move((3, 0), (3, 1))[1]
    action = m.poi_unreachable()
    assert first in m.investigated
    assert action[0] == "investigate"
    assert action[1] != first


# --- Status text ---

def test_status_text():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "PERSON"})
    assert "Searching" in m.status()[0]
    m.on_move((3, 0), (3, 1))
    assert m.status()[0] == "Investigating (3, 3)"
    m.on_arrival((3, 3))
    assert m.status()[0] == "Person found at (3, 3)!"

# --- Search coverage ---

def test_tiles_hidden_behind_a_peak_are_not_searched():
    grid = make_empty_grid()
    grid[1][3] = MOUNTAIN_TOP           # a peak directly in front of the drone
    m = Mission(grid, {}, heading="S")
    m.look((3, 0))
    assert (3, 1) in m.searched         # the peak itself is visible
    assert (3, 2) not in m.searched     # hidden behind it


def test_tiles_behind_an_ordinary_mountain_are_searched():
    grid = make_empty_grid()
    grid[1][3] = MOUNTAIN               # the drone flies above it and sees past it
    m = Mission(grid, {}, heading="S")
    m.look((3, 0))
    assert (3, 2) in m.searched


def test_tiles_behind_three_trees_are_not_searched():
    grid = make_empty_grid()
    for y in (1, 2, 3):
        grid[y][3] = TREE
    m = Mission(grid, {}, heading="S")
    m.look((3, 0))
    assert (3, 3) in m.searched         # visibility 25: still detectable
    assert (3, 4) not in m.searched     # visibility 12: too hidden

def test_diagonal_move_scans_diagonally():
    m = Mission(make_empty_grid(), {(5, 5): "PERSON"}, heading="N")
    # Moving down-right faces SE, so the person further along the diagonal is seen
    assert m.on_move((2, 2), (3, 3)) == ("found", (5, 5))


def test_heading_steady_on_zigzag_path():
    m = Mission(make_empty_grid(10, 10), {}, heading="S")
    path = [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (5, 2)]   # E, SE, E, SE, E
    headings = []
    for prev, cur in zip(path, path[1:]):
        m.on_move(prev, cur)
        headings.append(m.heading)
    assert headings == ["E", "SE", "SE", "SE", "SE"]


# --- Looking straight down ---

def test_flying_over_person_finds_them():
    m = Mission(make_empty_grid(), {(3, 1): "PERSON"}, heading="N")
    # Facing N, the person is behind the cone, but the drone flies right over them
    assert m.on_move((3, 0), (3, 1)) == ("found", (3, 1))


def test_flying_over_animal_identifies_it():
    m = Mission(make_empty_grid(), {(3, 1): "ANIMAL"}, heading="N")
    assert m.on_move((4, 1), (3, 1)) is None
    assert m.known[(3, 1)] == "ANIMAL"
    assert (3, 1) in m.searched


# --- After the person is found ---

def test_cone_follows_drone_after_person_found():
    m = Mission(make_empty_grid(), {(3, 3): "PERSON"})
    m.on_move((3, 0), (3, 1))
    assert m.found == (3, 3)
    m.on_move((3, 1), (4, 1))                  # operator keeps flying east
    assert m.heading == "SE"                   # S then E combined
    assert m.last_fov[0] == (5, 2)             # cone is in front of the new position
    assert m.on_move((4, 1), (5, 1)) is None   # no new actions after the person is found

# --- Duplicate POI regression tests (PBI-08) ---

def test_unknown_seen_from_several_positions_is_queued_once():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK", (2, 3): "ANIMAL"})
    m.on_move((3, 0), (3, 1))          # both unknown; one investigated, one queued
    queued = list(m.queue)
    m.on_move((3, 1), (3, 0))          # move away and back: seen again
    m.on_move((3, 0), (3, 1))
    assert m.queue == queued
    assert m.queue.count(queued[0]) == 1


def test_object_identified_from_distance_leaves_queue():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ANIMAL", (2, 3): "ROCK"})
    m.on_move((3, 0), (3, 1))
    queued = m.queue[0]
    m._record([(queued, "ROCK" if queued == (2, 3) else "ANIMAL", 100)])
    assert queued not in m.queue
    assert queued in m.investigated


def test_operator_clicks_during_investigation_do_not_duplicate():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK"})
    m.on_move((3, 0), (3, 1))
    assert m.current_poi == (3, 3)
    m.operator_go((0, 6))              # click while investigating
    m.operator_go((6, 6))              # and click again
    assert m.queue.count((3, 3)) == 1
    assert m.on_arrival((6, 6)) == ("investigate", (3, 3))   # resumes once
    assert m.queue == []


def test_unreachable_object_is_not_queued_again():
    grid = make_empty_grid()
    grid[2][3] = TREE
    m = Mission(grid, {(3, 3): "ROCK"})
    m.on_move((3, 0), (3, 1))
    m.poi_unreachable()
    m.on_move((3, 1), (3, 0))
    m.on_move((3, 0), (3, 1))          # seen as unknown again
    assert m.queue == [] and m.current_poi is None