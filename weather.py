"""
Weather drawn over the map: rain, fog and night.

The map picture itself never changes; each kind of weather is a layer drawn on top of it
every frame:
    RAIN   duller, cooler light, slanting streaks of rain and splashes on the ground
    FOG    a pale haze with soft banks of fog drifting across the map, over the drone;
           it thins out as you zoom in
    NIGHT  dark blue everywhere except where the drone's lights reach: a pool of light
           under the drone and its camera cone

How weather affects what the drone can see is in target_identifier.WEATHER_EFFECTS.
"""
import math
import random
import time

import numpy as np
import pygame

WEATHERS = ["CLEAR", "RAIN", "FOG", "NIGHT"]
LABELS = {"CLEAR": "Clear", "RAIN": "Rain", "FOG": "Fog", "NIGHT": "Night"}


def next_weather(weather: str) -> str:
    """The weather after this one, for the W key: Clear, Rain, Fog, Night, then Clear again."""
    i = WEATHERS.index(weather) if weather in WEATHERS else -1
    return WEATHERS[(i + 1) % len(WEATHERS)]


def zoom_share(renderer) -> float:
    """How far zoomed in the map is: 0 when it fits the window, 1 at the closest zoom."""
    from renderer import MAX_ZOOM                  # here, not at the top: renderer imports this module
    zoom = getattr(renderer, "zoom", 1.0)
    return max(0.0, min(1.0, math.log(max(zoom, 1.0)) / math.log(MAX_ZOOM)))


# --- Rain ---
RAIN_TINT = (176, 184, 198)        # multiplied over the map: duller, cooler light under cloud
RAIN_DENSITY = 1 / 9000            # streaks per screen pixel of map in view
RAIN_SPEED = (700, 950)            # points per second, zoomed all the way in
RAIN_LENGTH = (10, 18)             # points, zoomed all the way in
RAIN_SPEED_ZOOMED_OUT = 0.18       # share of that speed when the whole map is in view
RAIN_LENGTH_ZOOMED_OUT = 0.5       # share of that length when the whole map is in view
RAIN_SLANT = 0.25                  # sideways drift for each point of fall (the wind)
RAIN_COLOR = (214, 222, 234, 130)  # see-through, so it doesn't flicker hard over the map
SPLASH_RATE = 1 / 30000            # new splashes per second per screen pixel of map in view
SPLASH_LIFE = 0.28                 # seconds
SPLASH_SIZE = 7                    # points across when fully spread, zoomed all the way in

# --- Fog ---
FOG_COLOR = (234, 237, 241)
FOG_HAZE = 0.30                    # even haze over everything (0 none, 1 solid)
# Banks of fog: (size of the pattern in tiles, drift in tiles per second (x, y), thickest)
FOG_BANKS = ((23.0, (0.30, 0.10), 0.67), (13.7, (-0.18, 0.14), 0.43))
FOG_TEXTURE = 256                  # pixels: each bank's repeating pattern is made once at this size
FOG_STEP = 6                       # screen points between fog samples (smoothed in between)
FOG_ZOOMED_IN = 0.3                # share of the fog left at the closest zoom, so the map shows through
FOG_REFRESH = 0.1                  # seconds the fog picture is reused while the camera is still (it drifts slowly)

# --- Night ---
NIGHT_DARK = (8, 14, 38, 178)      # dark blue laid over the map
NIGHT_LIT = 8                      # darkness left (alpha) where the drone's lights are brightest
SPOTLIGHT_TILES = 1.7              # radius of the pool of light under the drone
CONE_LIGHT = 1.5                   # how bright the camera cone is lit (its far end is dimmer)
CONE_LIGHT_SOFTNESS = 0.4          # tiles over which the edge of the cone's light fades out


def tileable_noise(size: int, cells: tuple, rng) -> np.ndarray:
    """Soft noise (0 to 1) that repeats seamlessly every `size` pixels, both ways."""
    total = np.zeros((size, size), dtype=np.float32)
    weight = 0.0
    for i, count in enumerate(cells):
        grid = rng.random((count, count)).astype(np.float32)
        pos = np.arange(size, dtype=np.float32) * count / size
        i0 = pos.astype(int) % count
        i1 = (i0 + 1) % count
        t = pos - np.floor(pos)
        t = t * t * (3 - 2 * t)
        rows = grid[i0] * (1 - t)[:, None] + grid[i1] * t[:, None]
        layer = rows[:, i0] * (1 - t)[None, :] + rows[:, i1] * t[None, :]
        amp = 0.5 ** i
        total += amp * layer
        weight += amp
    return total / weight


def sample_repeating(pattern: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """
    Smoothly blended values of a repeating square pattern at fractional pixel positions:
    xs along the columns, ys down the rows. Returns an array of shape (len(ys), len(xs)).
    """
    n = pattern.shape[0]
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = (xs - x0).astype(np.float32)[None, :]
    fy = (ys - y0).astype(np.float32)[:, None]
    x0, x1 = x0 % n, (x0 + 1) % n
    y0, y1 = y0 % n, (y0 + 1) % n
    top, bottom = pattern[y0], pattern[y1]
    top = top[:, x0] * (1 - fx) + top[:, x1] * fx
    bottom = bottom[:, x0] * (1 - fx) + bottom[:, x1] * fx
    return top * (1 - fy) + bottom * fy


def light_sprite(radius: int, lit: int, dark: int) -> pygame.Surface:
    """
    A round patch of light: alpha `lit` in the middle easing out to `dark` at the edge.
    Blitted onto the darkness with BLEND_RGBA_MIN, it lifts the darkness there.
    """
    size = max(2, radius * 2)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    d = np.clip(np.hypot(xs - size / 2, ys - size / 2) / (size / 2), 0, 1)
    fade = d * d * (3 - 2 * d)
    sprite = pygame.Surface((size, size), pygame.SRCALPHA)
    sprite.fill(NIGHT_DARK[:3] + (255,))
    pygame.surfarray.pixels_alpha(sprite)[:] = (lit + (dark - lit) * fade).astype(np.uint8).T
    return sprite


class WeatherLayer:
    """Draws the current weather over the part of the map in view, and animates it."""

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self._clock = None
        self._t = 0.0
        self._dt = 0.0
        self._drops = []          # [x, y, length, speed] in points, relative to the view
        self._splashes = []       # [x, y, age]
        self._drop_area = None
        self._rain_layer = None   # see-through layer the streaks are drawn on
        self._rain_dirty = []     # where on that layer last frame's streaks are (only those get cleared and drawn)
        self._fog_base = None     # fog thickness patterns, one per bank, at FOG_TEXTURE pixels
        self._fog_small = None    # fog worked out at FOG_STEP points, before smoothing up
        self._fog_view = None     # (camera, time, picture) of the last fog drawn, reused for FOG_REFRESH
        self._lights = {}         # size -> pool of light under the drone
        self._spot_base = None    # that pool of light, drawn once at 256 pixels
        self._overlay = None      # reusable full-view surface

    # --- Time ---

    def _tick(self) -> float:
        now = time.perf_counter()
        dt = 0.0 if self._clock is None else min(0.1, now - self._clock)
        self._clock = now
        self._t += dt
        self._dt = dt
        return dt

    # --- Drawing ---

    def draw_ground(self, screen, renderer, sim, weather: str):
        """Weather at ground level, drawn over the map and objects but under the drone."""
        dt = self._tick()
        view = renderer.view_rect
        if weather == "CLEAR" or view.width <= 0 or view.height <= 0:
            return
        if weather == "RAIN":
            screen.fill(RAIN_TINT, view, special_flags=pygame.BLEND_RGB_MULT)
            near = RAIN_LENGTH_ZOOMED_OUT + (1 - RAIN_LENGTH_ZOOMED_OUT) * zoom_share(renderer)
            self._draw_splashes(screen, view, dt, renderer.ui_scale * near)
        elif weather == "NIGHT":
            self._draw_night(screen, renderer, sim, view)

    def draw_air(self, screen, renderer, weather: str):
        """Weather in the air, drawn over everything on the map: falling rain, and fog (the drone flies under it)."""
        view = renderer.view_rect
        if view.width <= 0 or view.height <= 0:
            return
        if weather == "RAIN":
            self._draw_rain(screen, renderer, view)
        elif weather == "FOG":
            self._draw_fog(screen, renderer, view)

    # --- Rain ---

    def _draw_rain(self, screen, renderer, view):
        """
        Streaks falling over the map. Zoomed out they fall slower and shorter, since the
        whole map is far away; they're drawn see-through on a layer so they're easy on the eye.
        """
        u = renderer.ui_scale
        area = (view.width, view.height)
        if self._drop_area != area:
            self._drop_area = area
            count = int(view.width * view.height * RAIN_DENSITY)
            # [x, y, length, speed]; length and speed are for the closest zoom
            self._drops = [[self.rng.uniform(0, view.width), self.rng.uniform(0, view.height),
                            self.rng.uniform(*RAIN_LENGTH) * u, self.rng.uniform(*RAIN_SPEED) * u]
                           for _ in range(count)]
            self._rain_layer = pygame.Surface(area, pygame.SRCALPHA)
            self._rain_layer.fill((0, 0, 0, 0))
            self._rain_dirty = []
        share = zoom_share(renderer)
        fast = RAIN_SPEED_ZOOMED_OUT + (1 - RAIN_SPEED_ZOOMED_OUT) * share
        long = RAIN_LENGTH_ZOOMED_OUT + (1 - RAIN_LENGTH_ZOOMED_OUT) * share
        layer = self._rain_layer
        for rect in self._rain_dirty:              # clear only where last frame's streaks were
            layer.fill((0, 0, 0, 0), rect)
        dirty = []
        dt = min(0.05, self._dt)
        width = max(1, round(u))
        for drop in self._drops:
            speed, length = drop[3] * fast, drop[2] * long
            drop[1] += speed * dt
            drop[0] += speed * RAIN_SLANT * dt
            if drop[1] > view.height:
                drop[1] -= view.height + length
                drop[0] = self.rng.uniform(-view.height * RAIN_SLANT, view.width)
            if drop[0] > view.width:
                drop[0] -= view.width
            x, y = drop[0], drop[1]
            dirty.append(pygame.draw.line(layer, RAIN_COLOR, (x, y), (x - length * RAIN_SLANT, y - length), width))
        # Copy just the little boxes around the streaks, not the whole layer.
        screen.blits([(layer, rect.move(view.topleft), rect) for rect in dirty], doreturn=False)
        self._rain_dirty = dirty

    def _draw_splashes(self, screen, view, dt: float, u: float):
        expected = view.width * view.height * SPLASH_RATE * dt
        while expected > 0:
            if self.rng.random() < min(1.0, expected):
                self._splashes.append([self.rng.uniform(0, view.width), self.rng.uniform(0, view.height), 0.0])
            expected -= 1
        alive = []
        for splash in self._splashes:
            splash[2] += dt
            if splash[2] >= SPLASH_LIFE:
                continue
            alive.append(splash)
            grow = splash[2] / SPLASH_LIFE
            w = max(2, round(SPLASH_SIZE * u * grow))
            rect = pygame.Rect(0, 0, w, max(1, w // 2))
            rect.center = (round(view.left + splash[0]), round(view.top + splash[1]))
            pygame.draw.ellipse(screen, RAIN_COLOR[:3], rect, 1)
        self._splashes = alive

    # --- Fog ---

    def _fog_patterns(self) -> list:
        """Each bank's repeating pattern of fog thickness (0 to 1), made once."""
        if self._fog_base is None:
            rng = np.random.default_rng(11)
            self._fog_base = []
            for _ in FOG_BANKS:
                noise = tileable_noise(FOG_TEXTURE, (2, 4, 8, 16, 32), rng)
                lo, hi = np.quantile(noise, (0.35, 0.92))          # about a third of the sky stays clear
                thick = np.clip((noise - lo) / (hi - lo), 0, 1)
                self._fog_base.append((thick * thick * (3 - 2 * thick)).astype(np.float32))
        return self._fog_base

    def _draw_fog(self, screen, renderer, view):
        """
        Haze and drifting banks of fog over the map and the drone. The fog is worked out at
        points FOG_STEP apart from exact map positions, so it stays fixed to the map and moves
        smoothly while zooming and panning. Zoomed in it thins out (FOG_ZOOMED_IN).
        """
        camera = (tuple(view), renderer.map_x_offset, renderer.map_y_offset, renderer.tile_w, renderer.tile_h)
        if self._fog_view is not None:
            last_camera, made, fog = self._fog_view
            if last_camera == camera and self._t - made < FOG_REFRESH:
                self._blit_fog(screen, view, fog)       # nothing moved and it barely drifted: reuse it
                return
        cols, rows = view.width // FOG_STEP + 2, view.height // FOG_STEP + 2
        tile = renderer.tile_w
        # Map position (in tiles) of each sample point.
        xs = (view.left + np.arange(cols) * FOG_STEP - renderer.map_x_offset) / tile
        ys = (view.top + np.arange(rows) * FOG_STEP - renderer.map_y_offset) / renderer.tile_h
        clear = np.full((rows, cols), 1 - FOG_HAZE, dtype=np.float32)
        for pattern, (tiles, (drift_x, drift_y), thickest) in zip(self._fog_patterns(), FOG_BANKS):
            scale = FOG_TEXTURE / tiles                                # pattern pixels per tile
            px = (xs - drift_x * self._t) * scale
            py = (ys - drift_y * self._t) * scale
            clear *= 1 - thickest * sample_repeating(pattern, px, py)
        strength = 1 - (1 - FOG_ZOOMED_IN) * zoom_share(renderer)
        alpha = ((1 - clear) * strength * 255).astype(np.uint8)

        if self._fog_small is None or self._fog_small.get_size() != (cols, rows):
            self._fog_small = pygame.Surface((cols, rows), pygame.SRCALPHA)
            self._fog_small.fill(FOG_COLOR + (0,))
        pygame.surfarray.pixels_alpha(self._fog_small)[:] = alpha.T
        fog = pygame.transform.smoothscale(self._fog_small, (cols * FOG_STEP, rows * FOG_STEP))
        self._fog_view = (camera, self._t, fog)
        self._blit_fog(screen, view, fog)

    def _blit_fog(self, screen, view, fog):
        clip = screen.get_clip()
        screen.set_clip(view)
        screen.blit(fog, view.topleft)
        screen.set_clip(clip)

    def _view_overlay(self, view, color) -> pygame.Surface:
        if self._overlay is None or self._overlay.get_size() != view.size:
            self._overlay = pygame.Surface(view.size, pygame.SRCALPHA)
        self._overlay.fill(color)
        return self._overlay

    # --- Night ---

    def _spotlight(self, size: int) -> pygame.Surface:
        """The round pool of light under the drone, size points across (one smooth sprite, resized)."""
        sprite = self._lights.get(size)
        if sprite is None:
            if self._spot_base is None:
                self._spot_base = light_sprite(128, NIGHT_LIT, NIGHT_DARK[3])
            if len(self._lights) > 40:
                self._lights.clear()
            sprite = self._lights[size] = pygame.transform.smoothscale(self._spot_base, (size, size))
        return sprite

    def _cone_light(self, renderer):
        """
        Light along the camera cone, made from the same smooth cone the map shades, so it
        glides and turns with the drone instead of jumping tile by tile. Returns
        (light, screen corner) or None.
        """
        cone = getattr(renderer, "cone_view", None)
        if cone is None:
            return None
        block, corner, size = cone
        rows, cols = block.shape
        d_x = cols / size[0] * renderer.tile_w                  # cone points per tile
        pad = max(2, round(d_x))                                 # a tile of dark around it, for the soft edge
        light = np.zeros((rows + 2 * pad, cols + 2 * pad), dtype=np.float32)
        light[pad:pad + rows, pad:pad + cols] = np.clip(block * CONE_LIGHT, 0, 1)
        dark, lit = NIGHT_DARK[3], NIGHT_LIT
        picture = pygame.Surface((light.shape[1], light.shape[0]), pygame.SRCALPHA)
        picture.fill(NIGHT_DARK[:3] + (255,))
        pygame.surfarray.pixels_alpha(picture)[:] = (dark - (dark - lit) * light).astype(np.uint8).T
        if hasattr(pygame.transform, "gaussian_blur"):           # pygame-ce: soften the edge
            picture = pygame.transform.gaussian_blur(picture, max(1, round(CONE_LIGHT_SOFTNESS * d_x)))
        scale_x, scale_y = size[0] / cols, size[1] / rows
        out = (round(picture.get_width() * scale_x), round(picture.get_height() * scale_y))
        corner = (corner[0] - pad * scale_x, corner[1] - pad * scale_y)
        return pygame.transform.smoothscale(picture, out), corner

    def _draw_night(self, screen, renderer, sim, view):
        """Dark blue over the map, with the drone's lights cut out of it: its camera cone and a pool below it."""
        dark = self._view_overlay(view, NIGHT_DARK)
        if getattr(sim, "mission", None) is not None:
            cone = self._cone_light(renderer)
            if cone is not None:
                light, (x, y) = cone
                dark.blit(light, (round(x - view.left), round(y - view.top)),
                          special_flags=pygame.BLEND_RGBA_MIN)
            spot = self._spotlight(max(2, round(2 * SPOTLIGHT_TILES * renderer.tile_w)))
            half = spot.get_width() / 2
            cx, cy = renderer.tile_center(sim.drone_draw_pos())
            dark.blit(spot, (round(cx - view.left - half), round(cy - view.top - half)),
                      special_flags=pygame.BLEND_RGBA_MIN)
        screen.blit(dark, view)
