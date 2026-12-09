"""Coordinate labels on the map: letters for columns along the top, numbers for rows down the side."""

import pytest

from renderer import column_label, label_step


def make_renderer(width=50, height=40):
    import pygame
    from renderer import Renderer
    pygame.init()
    return Renderer(pygame.display.set_mode((1250, 800)), width, height, 250)


@pytest.fixture
def renderer():
    import pygame
    r = make_renderer()
    yield r
    r.close()
    pygame.quit()


def settle(r, seconds=1.0):
    for _ in range(round(seconds * 60)):
        r.update(1 / 60, (0, 0))


def test_columns_are_named_like_a_spreadsheet():
    assert [column_label(x) for x in (0, 1, 25, 26, 27, 51, 52, 99)] == \
        ["A", "B", "Z", "AA", "AB", "AZ", "BA", "CV"]


def test_labels_thin_out_when_they_would_overlap():
    assert label_step(30, 20) == 1          # room for every label
    assert label_step(8, 20) == 5           # every 5th
    assert label_step(1, 20) == 20
    assert label_step(30, 20, smallest=2) == 2   # every 2nd unless zoomed all the way in


def test_every_label_only_at_the_closest_zoom(renderer):
    from renderer import MAX_ZOOM
    def column_gap():
        columns, _ = renderer.coordinate_labels()
        return columns[1][1] - columns[0][1]
    renderer.zoom_by(2.0)
    settle(renderer, 1.0)
    assert column_gap() >= 2 * renderer.tile_w - 1          # every 2nd column
    renderer.zoom_by(MAX_ZOOM)
    settle(renderer, 1.0)
    assert abs(column_gap() - renderer.tile_w) <= 1         # every column


def test_bands_lie_along_the_top_and_left_of_the_map_in_view(renderer):
    top, side = renderer.coordinate_bands()
    view = renderer.view_rect
    assert top.topleft == view.topleft and top.width == view.width
    assert side.left == view.left and side.top == top.bottom and side.bottom == view.bottom


def test_every_label_sits_over_its_own_column_and_row(renderer):
    columns, rows = renderer.coordinate_labels()
    assert len(columns) > 10 and len(rows) > 10
    for text, cx in columns:
        x = renderer.screen_to_tile((cx, renderer.view_rect.centery))[0]
        assert column_label(x) == text
    for text, cy in rows:
        y = renderer.screen_to_tile((renderer.view_rect.centerx, cy))[1]
        assert str(y + 1) == text


def test_labels_follow_the_map_and_grow_when_zoomed(renderer):
    size_before = renderer.coord_font_size()
    renderer.zoom_by(3.0, renderer.map_area.center)
    settle(renderer)
    renderer.pan_by(-300, -200)
    assert renderer.coord_font_size() > size_before         # bigger labels up close
    columns, rows = renderer.coordinate_labels()
    assert columns[0][0] not in ("A", "B", "C") and rows[0][0] not in ("1", "2", "3")
    assert len(columns) < 50                                 # only those in view
    assert abs((columns[1][1] - columns[0][1]) - renderer.tile_w) <= 1   # one per column
    for text, cx in columns:
        x = renderer.screen_to_tile((cx, renderer.view_rect.centery))[0]
        assert column_label(x) == text


def test_labels_are_smaller_on_a_bigger_map():
    import pygame
    small_map = make_renderer(20, 20)
    small = small_map.coord_font_size()
    small_map.close()
    big_map = make_renderer(100, 100)
    big = big_map.coord_font_size()
    columns, _ = big_map.coordinate_labels()
    big_map.close()
    pygame.quit()
    assert big < small
    assert len(columns) < 40                                 # and only every few columns get a label


def test_the_a1_button_toggles_coordinates():
    import pygame
    from game import Game
    g = Game(seed=1)
    try:
        r = g.renderer
        assert r.show_coords
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=r.coords_rect.center)
        assert g.handle_map_mouse(click) == "handled"
        assert not r.show_coords
        g.handle_map_mouse(click)
        assert r.show_coords
    finally:
        g.renderer.close()
        pygame.quit()