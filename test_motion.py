from motion import (lerp, lerp_point, HEADING_ANGLES, angle_difference, turn_toward,
                    ease_angle, look_ahead_angle,
                    cone_weights, fade_toward, beam_brightness, BEAM_FAR)
from target_identifier import get_fov_cells, DIRECTIONS


# --- Blending between tiles ---

def test_lerp_endpoints_and_middle():
    assert lerp(2, 6, 0) == 2
    assert lerp(2, 6, 1) == 6
    assert lerp(2, 6, 0.5) == 4


def test_lerp_point_moves_diagonally():
    assert lerp_point((1, 1), (2, 2), 0.5) == (1.5, 1.5)


# --- Turning ---

def test_heading_angles_point_the_right_way():
    assert HEADING_ANGLES["E"] == 0
    assert HEADING_ANGLES["N"] == 90
    assert HEADING_ANGLES["NE"] == 45
    assert HEADING_ANGLES["S"] == 270


def test_angle_difference_takes_the_short_way():
    assert angle_difference(0, 90) == 90        # E to N: turn left 90
    assert angle_difference(90, 0) == -90       # N to E: turn right 90
    assert angle_difference(350, 10) == 20      # across 0, not the long way round
    assert angle_difference(10, 350) == -20


def test_turn_toward_east_to_north_passes_northeast():
    angle = turn_toward(0, 90, 45)
    assert angle == 45                          # NE on the way to N
    assert turn_toward(angle, 90, 45) == 90


def test_turn_toward_wraps_across_zero():
    assert turn_toward(350, 10, 15) == 5


def test_turn_toward_stops_at_target():
    assert turn_toward(80, 90, 45) == 90        # no overshoot


# --- Smooth view cone ---

def test_cone_matches_scanned_tiles_at_rest():
    # Whole-tile position, angle exactly on a heading: same tiles as scanning uses.
    for heading in DIRECTIONS:
        weights = cone_weights((10, 10), HEADING_ANGLES[heading], (21, 21))
        drawn = {cell for cell, w in weights.items() if w > 0.5}
        assert drawn == set(get_fov_cells((10, 10), heading, (21, 21)))
        assert all(w in (0, 1) or abs(w - 1) < 1e-9 for w in weights.values())


def test_cone_fades_between_tiles_while_moving():
    weights = cone_weights((10.5, 10), HEADING_ANGLES["E"], (21, 21))
    assert any(0 < w < 1 for w in weights.values())     # edges partly covered


def test_cone_changes_gradually_with_position():
    before = cone_weights((10.0, 10), HEADING_ANGLES["E"], (21, 21))
    after = cone_weights((10.1, 10), HEADING_ANGLES["E"], (21, 21))
    cells = set(before) | set(after)
    biggest_jump = max(abs(before.get(c, 0) - after.get(c, 0)) for c in cells)
    assert biggest_jump <= 0.25                          # no tile pops on or off


def test_cone_blends_between_headings_while_turning():
    halfway = cone_weights((10, 10), 22.5, (21, 21))     # between E and NE
    east = set(get_fov_cells((10, 10), "E", (21, 21)))
    northeast = set(get_fov_cells((10, 10), "NE", (21, 21)))
    only_east = east - northeast
    assert only_east
    assert all(abs(halfway[c] - 0.5) < 1e-9 for c in only_east)


def test_cone_stays_on_the_map():
    weights = cone_weights((0, 0), HEADING_ANGLES["NW"], (10, 10))
    assert weights == {}


# --- Cone fading ---

def test_fade_moves_toward_target_without_overshooting():
    up = fade_toward(0.0, 1.0, 0.05)
    assert 0 < up < 1
    down = fade_toward(1.0, 0.0, 0.05)
    assert 0 < down < 1


def test_fade_reaches_target_given_time():
    assert abs(fade_toward(0.0, 1.0, 2.0) - 1.0) < 1e-6


def test_fade_out_is_slower_than_fade_in():
    lit = fade_toward(0.0, 1.0, 0.1)            # gained this much
    dimmed = 1.0 - fade_toward(1.0, 0.0, 0.1)   # lost this much
    assert lit > dimmed                         # quick to appear, slow to leave


def test_fade_is_frame_rate_independent():
    one_frame = fade_toward(0.0, 1.0, 0.1)
    two_frames = fade_toward(fade_toward(0.0, 1.0, 0.05), 1.0, 0.05)
    assert abs(one_frame - two_frames) < 1e-9


def test_beam_is_brightest_near_drone_and_dims_with_distance():
    assert beam_brightness(1) == 1.0
    assert abs(beam_brightness(6) - BEAM_FAR) < 1e-9
    values = [beam_brightness(d / 2) for d in range(2, 13)]
    assert values == sorted(values, reverse=True)


# --- Easing turns and looking ahead ---

def test_ease_angle_moves_fast_then_settles():
    first = ease_angle(0, 90, 0.016, 0.06, 10000)
    assert 0 < first < 90
    angle = 0
    for _ in range(60):                        # one second at 60 fps
        angle = ease_angle(angle, 90, 1 / 60, 0.06, 10000)
    assert angle == 90


def test_ease_angle_respects_max_rate():
    assert ease_angle(0, 90, 0.1, 0.01, 100) == 10


def test_ease_angle_takes_the_short_way_across_zero():
    angle = ease_angle(10, 300, 0.016, 0.06, 10000)   # 70 degrees clockwise, not 290 the long way
    assert 300 < angle < 360 or angle < 10


def test_look_ahead_angle_sees_the_corner_coming():
    # at (0.5, 0) heading east to (1, 0), then the route turns south to (1, 1)
    angle = look_ahead_angle([(0.5, 0), (1, 0), (1, 1)], 1.2)
    assert 270 < angle < 360                   # between east (0) and south (270)


def test_look_ahead_angle_needs_a_path():
    assert look_ahead_angle([(0, 0)], 1.0) is None


# --- Smooth drawn cone ---

def test_smooth_cone_covers_the_same_tiles_as_the_tile_cone():
    from motion import cone_field
    for heading in ["E", "NE", "N", "SW"]:
        field = cone_field((10, 10), HEADING_ANGLES[heading], 0, 0, 21, 21, detail=1)
        smooth = {(x, y) for y in range(21) for x in range(21) if field[y, x] > 0.5}
        tiles = {cell for cell, w in cone_weights((10, 10), HEADING_ANGLES[heading], (21, 21)).items()
                 if w > 0.5}
        assert smooth == tiles


def test_smooth_cone_edge_is_anti_aliased_not_blocky():
    from motion import cone_field
    field = cone_field((10, 10), 30, 0, 0, 21, 21, detail=6)
    partial = ((field > 0.05) & (field < 0.5)).sum()
    assert partial > 0                         # soft edge pixels exist
    assert field.max() <= 1.0 and field.min() >= 0.0


def test_fade_field_matches_fade_toward():
    import numpy as np
    from motion import fade_field
    current = np.array([0.0, 1.0, 0.5])
    target = np.array([1.0, 0.0, 0.5])
    faded = fade_field(current, target, 0.05)
    assert abs(faded[0] - fade_toward(0.0, 1.0, 0.05)) < 1e-9
    assert abs(faded[1] - fade_toward(1.0, 0.0, 0.05)) < 1e-9
    assert faded[2] == 0.5
