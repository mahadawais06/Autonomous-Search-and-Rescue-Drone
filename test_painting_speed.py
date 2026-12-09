"""Painting new maps quickly: a preview first, and less work for the same picture."""

import time

import numpy as np

import satellite


def test_a_quick_preview_shows_first_then_the_full_picture():
    import pygame
    from renderer import Renderer
    from simulation import Simulation
    pygame.init()
    r = Renderer(pygame.display.set_mode((1250, 800)), 50, 40, 250, background_bake=True)
    sim = Simulation(50, 40, seed=3, log=lambda *_: None)
    try:
        full_width = r.detail_tile * 50
        widths = []
        deadline = time.perf_counter() + 60
        while time.perf_counter() < deadline:
            r.update(1 / 60, (0, 0))
            r.draw(sim, None, None, True)
            if r._satellite is not None:
                widths.append(r._satellite.get_width())
                if widths[-1] == full_width and r._refining is None:
                    break
            time.sleep(0.02)
        assert widths[0] < full_width                    # the preview came first
        assert widths[-1] == full_width                  # then the full-detail picture replaced it
        assert r._pending is None and r._refining is None
    finally:
        r.close()
        pygame.quit()


def test_wide_blur_looks_like_box_blur():
    rng = np.random.default_rng(0)
    mask = (rng.random((40, 50)) > 0.5).astype(np.float32)
    mask = np.kron(mask, np.ones((20, 20), dtype=np.float32))     # tile-sized blocks, like a cover mask
    slow, quick = satellite.box_blur(mask, 24), satellite.wide_blur(mask, 24)
    assert quick.shape == mask.shape
    assert np.abs(slow - quick).mean() < 0.04 and np.abs(slow - quick).max() < 0.2


def test_crowns_are_only_worked_out_where_something_grows():
    density = np.zeros((400, 400), dtype=np.float32)
    density[150:250, 150:250] = 0.9
    height = satellite.crown_heights(density, np.random.default_rng(1), 2.0)
    assert height[150:250, 150:250].mean() > 0.2
    assert not height[:100].any() and not height[:, :100].any()   # nothing far from the trees


def test_too_small_to_see_is_skipped():
    density = np.full((50, 50), 0.9, dtype=np.float32)
    height, tint = satellite.crown_heights(density, np.random.default_rng(1), 0.1, tints=True)
    assert not height.any() and not tint.any()