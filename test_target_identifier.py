import pytest

from target_identifier import (
    EMPTY, TREE, MOUNTAIN, MOUNTAIN_TOP, BIG_MOUNTAIN, BIG_MOUNTAIN_PART,
    heading_from_move,
    heading_toward,
    smoothed_heading,
    inspect,
    find_person,
    place_objects,
    get_fov_cells,
    get_path_cells,
    get_visibility,
    classify,
    scan,
    get_pois,
    is_person,
)


class FakeTile:
    """Any object with an icon_num tile code."""
    def __init__(self, icon_num):
        self.icon_num = icon_num


def make_empty_grid(width=5, height=5):
    return [[EMPTY for _ in range(width)] for _ in range(height)]


# --- Classification ---

def test_classify_thresholds():
    assert classify("PERSON", 100) == "PERSON"
    assert classify("PERSON", 75) == "PERSON"
    assert classify("PERSON", 74) == "UNKNOWN"
    assert classify("PERSON", 25) == "UNKNOWN"
    assert classify("PERSON", 24) is None
    assert classify("PERSON", 0) is None


# --- Field of View (FOV) ---

def test_south_cone_shape():
    cells = get_fov_cells((2, 0), "S", (5, 5), depth=3, half_width=2)
    assert set(cells) == {
        (2, 1),
        (1, 2), (2, 2), (3, 2),
        (0, 3), (1, 3), (2, 3), (3, 3), (4, 3),
    }


def test_north_cone_shape():
    cells = get_fov_cells((2, 4), "N", (5, 5), depth=2, half_width=2)
    assert set(cells) == {(2, 3), (1, 2), (2, 2), (3, 2)}


def test_east_cone_shape():
    cells = get_fov_cells((0, 2), "E", (5, 5), depth=2, half_width=2)
    assert set(cells) == {(1, 2), (2, 1), (2, 2), (2, 3)}


def test_west_cone_shape():
    cells = get_fov_cells((4, 2), "W", (5, 5), depth=2, half_width=2)
    assert set(cells) == {(3, 2), (2, 1), (2, 2), (2, 3)}


def test_cone_fully_off_grid_is_empty():
    cells = get_fov_cells((0, 0), "N", (5, 5), depth=3, half_width=2)
    assert set(cells) == set()


def test_cone_clipped_at_side_edge():
    cells = get_fov_cells((0, 0), "S", (5, 5), depth=2, half_width=2)
    assert set(cells) == {(0, 1), (0, 2), (1, 2)}


def test_non_square_grid_bounds():
    cells = get_fov_cells((2, 0), "S", (6, 3), depth=4, half_width=2)
    assert set(cells) == {(2, 1), (1, 2), (2, 2), (3, 2)}


def test_invalid_heading():
    with pytest.raises(ValueError):
        get_fov_cells((2, 2), "UP", (5, 5))


# --- Path (no diagonals) ---

def test_path_straight_ahead():
    assert get_path_cells((2, 0), "S", (2, 3)) == [(2, 1), (2, 2)]


def test_path_goes_forward_then_sideways():
    # From (2, 0) facing S to (0, 3): down column 2, then left along row 3
    assert get_path_cells((2, 0), "S", (0, 3)) == [
        (2, 1), (2, 2), (2, 3), (1, 3)
    ]


def test_path_east_heading():
    # Facing E: along row 2 first, then up column 3
    assert get_path_cells((0, 2), "E", (3, 1)) == [(1, 2), (2, 2), (3, 2)]


def test_path_never_steps_diagonally():
    path = [(2, 0)] + get_path_cells((2, 0), "S", (4, 4)) + [(4, 4)]
    for (c1, r1), (c2, r2) in zip(path, path[1:]):
        assert abs(c1 - c2) + abs(r1 - r2) == 1


# --- Visibility ---

def test_clear_line_full_visibility():
    grid = make_empty_grid()
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 100


def test_one_tree_halves_visibility():
    grid = make_empty_grid()
    grid[1][2] = TREE
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 50


def test_two_trees_reduce_visibility_to_25():
    grid = make_empty_grid()
    grid[1][2] = TREE
    grid[2][2] = TREE
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 25


def test_peak_blocks_visibility():
    grid = make_empty_grid()
    grid[1][2] = MOUNTAIN_TOP
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 0


def test_ordinary_mountain_tiles_do_not_block_visibility():
    # The drone flies above ordinary mountains, so only the peaks block its view.
    for tile in (MOUNTAIN, BIG_MOUNTAIN, BIG_MOUNTAIN_PART):
        grid = make_empty_grid()
        grid[1][2] = tile
        assert get_visibility(grid, (2, 0), (2, 3), "S") == 100


def test_obstacle_in_target_cell_does_not_block_itself():
    grid = make_empty_grid()
    grid[3][2] = MOUNTAIN
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 100


def test_tree_on_off_axis_path():
    grid = make_empty_grid()
    grid[1][2] = TREE   # position (2, 1)
    # Path from (2, 0) to (1, 2) is (2, 1), (2, 2)
    assert get_visibility(grid, (2, 0), (1, 2), "S") == 50


def test_visibility_on_non_square_grid():
    grid = make_empty_grid(width=6, height=3)
    grid[1][4] = TREE   # position (4, 1)
    assert get_visibility(grid, (4, 0), (4, 2), "S") == 50


def test_works_with_tile_objects():
    # Environment code stores Tile objects with an icon_num attribute.
    grid = [[FakeTile(EMPTY) for _ in range(5)] for _ in range(5)]
    grid[1][2] = FakeTile(TREE)
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 50


# --- Scan ---

def test_scan_finds_multiple_objects():
    grid = make_empty_grid()
    objects = {
        (2, 1): "PERSON",
        (1, 2): "ANIMAL",
        (3, 3): "ROCK",
    }
    detections = scan(grid, objects, (2, 0), "S")
    assert set(detections) == {
        ((2, 1), "PERSON", 100),
        ((1, 2), "ANIMAL", 100),
        ((3, 3), "ROCK", 100),
    }


def test_scan_reports_unknown_through_tree():
    grid = make_empty_grid()
    grid[1][2] = TREE
    detections = scan(grid, {(2, 3): "PERSON"}, (2, 0), "S")
    assert detections == [((2, 3), "UNKNOWN", 50)]


def test_scan_ignores_objects_outside_fov():
    grid = make_empty_grid()
    detections = scan(grid, {(4, 0): "PERSON"}, (2, 0), "S")
    assert detections == []


def test_scan_ignores_objects_below_detection_threshold():
    grid = make_empty_grid()
    grid[1][2] = TREE
    grid[2][2] = TREE
    grid[3][2] = TREE
    detections = scan(grid, {(2, 4): "PERSON"}, (2, 0), "S")
    assert detections == []


def test_scan_on_environment_map():
    # Hand-made map with big mountains (10 wide, 8 tall)
    tile_m = [[0,1,1,1,1,2,3,4,1,1],
              [0,0,1,1,0,2,4,4,1,1],
              [0,0,0,1,2,3,4,2,1,1],
              [0,1,0,2,2,4,4,2,0,1],
              [0,1,1,1,3,4,1,1,0,1],
              [1,1,1,2,4,4,1,2,0,0],
              [0,1,1,1,2,2,1,1,0,0],
              [1,1,1,0,2,0,1,1,1,0]]
    objects = {(0, 3): "PERSON", (1, 3): "ANIMAL"}
    # Drone at top-left facing S: column 0 is clear down to row 3.
    detections = scan(tile_m, objects, (0, 0), "S")
    assert ((0, 3), "PERSON", 100) in detections


# --- POIs ---

def test_get_pois_returns_only_unknown():
    detections = [
        ((2, 1), "PERSON", 100),
        ((2, 3), "UNKNOWN", 50),
        ((1, 2), "ANIMAL", 100),
        ((3, 3), "UNKNOWN", 25),
    ]
    assert get_pois(detections) == [(2, 3), (3, 3)]


def test_get_pois_empty_when_nothing_unknown():
    assert get_pois([((2, 1), "PERSON", 100)]) == []


def test_find_person():
    detections = [((2, 3), "UNKNOWN", 50), ((1, 2), "PERSON", 100)]
    assert find_person(detections) == (1, 2)
    assert find_person([((2, 3), "UNKNOWN", 50)]) is None


# --- Heading ---

def test_heading_cardinal_moves():
    assert heading_from_move((2, 2), (2, 1), "S") == "N"
    assert heading_from_move((2, 2), (3, 2), "N") == "E"
    assert heading_from_move((2, 2), (2, 3), "N") == "S"
    assert heading_from_move((2, 2), (1, 2), "N") == "W"


def test_heading_no_move_keeps_last():
    assert heading_from_move((2, 2), (2, 2), "E") == "E"


def test_heading_diagonal_moves():
    assert heading_from_move((2, 2), (3, 3), "N") == "SE"
    assert heading_from_move((2, 2), (1, 3), "N") == "SW"
    assert heading_from_move((2, 2), (1, 1), "S") == "NW"
    assert heading_from_move((2, 2), (3, 1), "S") == "NE"


def test_scan_works_after_diagonal_move():
    grid = make_empty_grid()
    heading = heading_from_move((1, 0), (2, 1), "N")
    assert heading == "SE"
    detections = scan(grid, {(4, 3): "PERSON"}, (2, 1), heading)
    assert detections == [((4, 3), "PERSON", 100)]


# --- Environment compatibility ---

def test_unlisted_tile_code_counts_as_clear():
    # Codes that aren't trees or mountains don't block the view
    grid = make_empty_grid()
    grid[1][2] = -1
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 100


def test_scan_on_tile_objects():
    # Same size as the game map (20 wide, 16 tall)
    grid = [[FakeTile(EMPTY) for _ in range(20)] for _ in range(16)]
    grid[1][2] = FakeTile(TREE)
    objects = {(2, 2): "PERSON", (3, 3): "ROCK"}
    detections = scan(grid, objects, (2, 0), "S")
    assert ((2, 2), "UNKNOWN", 50) in detections
    assert ((3, 3), "UNKNOWN", 50) in detections


# --- Object placement ---

def test_place_objects_counts():
    grid = make_empty_grid(width=10, height=10)
    objects = place_objects(grid, {"PERSON": 1, "ANIMAL": 3, "ROCK": 2}, seed=1)
    types = list(objects.values())
    assert sum(is_person(t) for t in types) == 1   # "PERSON" becomes one kind of person
    assert types.count("ANIMAL") == 3
    assert types.count("ROCK") == 2


def test_place_objects_avoids_peaks_and_excluded():
    grid = make_empty_grid()
    for x in range(5):
        grid[2][x] = MOUNTAIN_TOP
    objects = place_objects(grid, {"ROCK": 10}, exclude=[(0, 0)], seed=2)
    for (x, y) in objects:
        assert grid[y][x] != MOUNTAIN_TOP
        assert (x, y) != (0, 0)


def test_place_objects_same_seed_same_layout():
    grid = make_empty_grid(width=10, height=10)
    assert place_objects(grid, seed=42) == place_objects(grid, seed=42)


def test_place_objects_too_many_raises():
    grid = make_empty_grid(width=2, height=2)
    with pytest.raises(ValueError):
        place_objects(grid, {"ROCK": 5})


# --- Close inspection ---


def test_heading_toward():
    assert heading_toward((2, 2), (2, 0)) == "N"
    assert heading_toward((2, 2), (2, 4)) == "S"
    assert heading_toward((2, 2), (0, 2)) == "W"
    assert heading_toward((2, 2), (5, 3)) == "E"    # mostly east
    assert heading_toward((2, 2), (3, 3)) == "SE"   # exactly diagonal
    assert heading_toward((2, 2), (4, 3)) == "SE"   # closer to SE than to E
    assert heading_toward((2, 2), (0, 0)) == "NW"
    assert heading_toward((2, 2), (2, 2)) == "S"    # own tile


def test_inspect_from_above_always_identifies():
    grid = make_empty_grid()
    grid[2][2] = TREE                    # person standing under a tree
    assert inspect(grid, {(2, 2): "PERSON"}, (2, 2), (2, 2)) == "PERSON"


def test_inspect_adjacent_clear_view():
    grid = make_empty_grid()
    assert inspect(grid, {(2, 3): "ANIMAL"}, (2, 2), (2, 3)) == "ANIMAL"


def test_inspect_through_tree_is_unknown():
    grid = make_empty_grid()
    grid[2][2] = TREE
    assert inspect(grid, {(2, 3): "ROCK"}, (2, 1), (2, 3)) == "UNKNOWN"


def test_inspect_empty_tile_returns_none():
    grid = make_empty_grid()
    assert inspect(grid, {}, (2, 2), (2, 3)) is None

# --- Diagonal FOV ---

def test_southeast_cone_shape():
    cells = get_fov_cells((0, 0), "SE", (10, 10), depth=3, half_width=1)
    assert set(cells) == {
        (1, 1),
        (2, 1), (1, 2), (2, 2),
        (3, 2), (2, 3), (3, 3),
    }


def test_each_diagonal_points_its_own_way():
    expected_first = {"NE": (6, 4), "SE": (6, 6), "SW": (4, 6), "NW": (4, 4)}
    for heading, first in expected_first.items():
        cells = get_fov_cells((5, 5), heading, (11, 11))
        assert cells[0] == first          # nearest cell is one diagonal step away
        dx = first[0] - 5
        dy = first[1] - 5
        for (x, y) in cells:              # every cell is on the heading's side
            assert (x - 5) * dx > 0 and (y - 5) * dy > 0


def test_diagonal_and_straight_cones_are_the_same_size():
    for heading in ("N", "NE", "E", "SE", "S", "SW", "W", "NW"):
        assert len(get_fov_cells((10, 10), heading, (21, 21))) == 19


def test_diagonal_cone_clipped_at_edges():
    assert get_fov_cells((0, 0), "NW", (5, 5)) == []
    cells = get_fov_cells((4, 0), "SE", (5, 5))
    assert cells == []                    # the east edge cuts off the whole cone
    cells = get_fov_cells((3, 3), "SE", (5, 5), depth=3, half_width=1)
    assert set(cells) == {(4, 4)}


def test_cardinal_cones_unchanged():
    # Same shape as before diagonal headings were added
    cells = get_fov_cells((2, 0), "S", (5, 5), depth=3, half_width=2)
    assert set(cells) == {
        (2, 1),
        (1, 2), (2, 2), (3, 2),
        (0, 3), (1, 3), (2, 3), (3, 3), (4, 3),
    }


def test_diagonal_path_steps_diagonally_then_straight():
    assert get_path_cells((0, 0), "SE", (3, 3)) == [(1, 1), (2, 2)]
    assert get_path_cells((0, 0), "SE", (3, 1)) == [(1, 1), (2, 1)]
    assert get_path_cells((4, 4), "NW", (1, 2)) == [(3, 3), (2, 2)]


def test_tree_halves_diagonal_visibility():
    grid = make_empty_grid()
    grid[1][1] = TREE
    assert get_visibility(grid, (0, 0), (3, 3), "SE") == 50


def test_peak_blocks_diagonal_visibility():
    grid = make_empty_grid()
    grid[2][2] = MOUNTAIN_TOP
    assert get_visibility(grid, (0, 0), (3, 3), "SE") == 0
    assert get_visibility(grid, (0, 0), (2, 1), "SE") == 100   # off the blocked line


def test_scan_through_diagonal_trees():
    grid = make_empty_grid()
    grid[1][1] = TREE
    detections = scan(grid, {(2, 2): "ANIMAL", (3, 2): "ROCK"}, (0, 0), "SE")
    assert set(detections) == {((2, 2), "UNKNOWN", 50), ((3, 2), "UNKNOWN", 50)}


def test_inspect_diagonal_neighbor():
    grid = make_empty_grid()
    assert inspect(grid, {(3, 3): "PERSON"}, (2, 2), (3, 3)) == "PERSON"


# --- Smoothed heading ---

def test_smoothed_heading_first_move_uses_the_move():
    assert smoothed_heading(None, (1, 1), "N") == "SE"
    assert smoothed_heading(None, (1, 0), "N") == "E"


def test_smoothed_heading_steady_on_zigzag():
    # E, SE, E, SE ... keeps facing SE instead of flipping every step
    steps = [(1, 0), (1, 1), (1, 0), (1, 1), (1, 0)]
    heading, last = "S", None
    seen = []
    for step in steps:
        heading = smoothed_heading(last, step, heading)
        last = step
        seen.append(heading)
    assert seen[1:] == ["SE"] * 4


def test_smoothed_heading_straight_line_unchanged():
    assert smoothed_heading((1, 0), (1, 0), "N") == "E"
    assert smoothed_heading((1, 1), (1, 1), "N") == "SE"


def test_smoothed_heading_turn_passes_through_diagonal():
    assert smoothed_heading((1, 0), (0, -1), "E") == "NE"   # E then N


def test_smoothed_heading_reversal_and_no_move():
    assert smoothed_heading((1, 0), (-1, 0), "E") == "W"    # turned around
    assert smoothed_heading((1, 0), (0, 0), "E") == "E"     # did not move


# --- Looking straight down ---

def test_scan_identifies_object_directly_below():
    grid = make_empty_grid()
    detections = scan(grid, {(2, 2): "PERSON"}, (2, 2), "N")
    assert detections == [((2, 2), "PERSON", 100)]


def test_object_below_identified_even_under_a_tree():
    grid = make_empty_grid()
    grid[2][2] = TREE
    detections = scan(grid, {(2, 2): "ANIMAL"}, (2, 2), "SE")
    assert detections == [((2, 2), "ANIMAL", 100)]


def test_scan_reports_below_and_cone_together():
    grid = make_empty_grid()
    objects = {(2, 0): "ROCK", (2, 2): "ANIMAL"}
    detections = scan(grid, objects, (2, 0), "S")
    assert set(detections) == {((2, 0), "ROCK", 100), ((2, 2), "ANIMAL", 100)}
    

def test_mountain_tops_block_visibility_like_mountains():
    from target_identifier import MOUNTAIN_TOP
    grid = make_empty_grid()
    grid[1][2] = MOUNTAIN_TOP
    assert get_visibility(grid, (2, 0), (2, 3), "S") == 0