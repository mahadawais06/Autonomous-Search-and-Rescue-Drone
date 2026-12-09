from astar import astar
from grid import Grid
from rover import Rover, OptimisticGrid, MOVING, SUCCESS


def make_grid(width=6, height=6, walls=()):
    grid = Grid(width, height, obstacle_ratio=0.0)
    for x, y in walls:
        grid.grid[y][x] = 1
    return grid


# --- A* ---

def test_astar_takes_diagonals():
    path, _ = astar(make_grid(), (0, 0), (3, 3))
    assert path == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_astar_path_is_shortest_with_diagonals():
    # 2 diagonal steps and 3 straight ones get from (0, 0) to (5, 2): 6 cells.
    path, _ = astar(make_grid(), (0, 0), (5, 2))
    assert len(path) == 6


def test_astar_goes_straight_to_a_tile_in_line():
    # A diagonal step is longer than a straight one, so no zigzag or V-shaped detour.
    path, _ = astar(make_grid(), (0, 2), (5, 2))
    assert path == [(x, 2) for x in range(6)]


def test_astar_path_has_the_fewest_diagonals_needed():
    path, _ = astar(make_grid(), (0, 0), (5, 2))
    diagonals = sum(1 for a, b in zip(path, path[1:]) if a[0] != b[0] and a[1] != b[1])
    assert diagonals == 2


def test_astar_unreachable_returns_none():
    walls = [(2, y) for y in range(6)]
    path, _ = astar(make_grid(walls=walls), (0, 0), (5, 5))
    assert path is None


def test_optimistic_grid_has_no_duplicate_neighbors():
    neighbors = OptimisticGrid(make_grid()).get_neighbors(2, 2)
    assert len(neighbors) == len(set(neighbors)) == 8


# --- Real-time update(dt) ---

def test_update_waits_until_a_full_step_has_elapsed():
    rover = Rover(make_grid(), (0, 0), (5, 0), speed=2.0)
    assert rover.update(0.25) == []          # half a step
    assert rover.position == (0, 0)
    assert rover.update(0.25) == [(1, 0)]    # now a full step
    assert rover.position == (1, 0)


def test_large_dt_moves_several_cells():
    rover = Rover(make_grid(), (0, 0), (5, 0), speed=2.0)
    assert rover.update(1.5) == [(1, 0), (2, 0), (3, 0)]


def test_movement_is_frame_rate_independent():
    # Power-of-two frame times so the sums are exact.
    fast = Rover(make_grid(), (0, 0), (5, 5), speed=3.0)
    slow = Rover(make_grid(), (0, 0), (5, 5), speed=3.0)
    for _ in range(64):
        fast.update(1 / 64)
    for _ in range(4):
        slow.update(1 / 4)
    assert fast.position == slow.position == (3, 3)


def test_update_reaches_goal_and_stops():
    rover = Rover(make_grid(), (0, 0), (2, 0), speed=1.0)
    assert rover.state == MOVING
    assert rover.update(10.0) == [(1, 0), (2, 0)]
    assert rover.state == SUCCESS
    assert rover.update(1.0) == []


def test_update_routes_around_walls():
    walls = [(2, y) for y in range(5)]       # gap at (2, 5)
    rover = Rover(make_grid(walls=walls), (0, 0), (4, 0), speed=1.0)
    visited = rover.update(100.0)
    assert rover.state == SUCCESS
    assert not set(visited) & set(walls)


def test_start_on_goal_is_already_done():
    rover = Rover(make_grid(), (1, 1), (1, 1))
    assert rover.state == SUCCESS
    assert rover.update(1.0) == []


# --- run() ---

def test_run_success():
    rover = Rover(make_grid(), (0, 0), (5, 5))
    assert rover.run() == 'success'
    assert rover.position == (5, 5)


def test_run_unreachable():
    walls = [(2, y) for y in range(6)]
    rover = Rover(make_grid(walls=walls), (0, 0), (5, 5))
    assert not rover.is_goal_reachable()
    assert rover.run() == 'unreachable'


# --- Smooth movement support ---

def test_next_cell_known_before_first_move():
    rover = Rover(make_grid(), (0, 0), (3, 0), speed=1.0)
    rover.plan_ahead()
    assert rover.position == (0, 0)
    assert rover.next_cell == (1, 0)


def test_step_progress_runs_from_0_to_1():
    rover = Rover(make_grid(), (0, 0), (3, 0), speed=2.0)
    rover.update(0.25)                       # half a step at 2 cells/s
    assert rover.step_progress == 0.5
    rover.update(0.25)                       # step completes
    assert rover.position == (1, 0)
    assert rover.step_progress == 0.0


def test_no_next_cell_at_goal():
    rover = Rover(make_grid(), (0, 0), (1, 0), speed=1.0)
    rover.update(1.0)
    assert rover.next_cell is None
    assert rover.step_progress == 0.0


# --- Equal speed in all directions ---

def test_diagonal_step_takes_longer_with_diagonal_cost():
    rover = Rover(make_grid(), (0, 0), (3, 3), speed=1.0, diagonal_cost=2 ** 0.5)
    assert rover.update(1.0) == []           # a straight step's worth of time isn't enough
    assert rover.update(0.42) == [(1, 1)]    # sqrt(2) = 1.414 seconds in total


def test_straight_steps_unaffected_by_diagonal_cost():
    rover = Rover(make_grid(), (0, 0), (3, 0), speed=1.0, diagonal_cost=2 ** 0.5)
    assert rover.update(1.0) == [(1, 0)]


def test_progress_accounts_for_diagonal_cost():
    rover = Rover(make_grid(), (0, 0), (3, 3), speed=1.0, diagonal_cost=2.0)
    rover.update(1.0)
    assert rover.step_progress == 0.5        # halfway through a 2-unit step


def test_default_keeps_diagonals_as_fast_as_straight():
    rover = Rover(make_grid(), (0, 0), (3, 3), speed=1.0)
    assert rover.update(1.0) == [(1, 1)]
