"""
Pygame drawing for the simulation. Reads simulation state; never changes it.

The map is a flat, top-down satellite-style picture (see satellite.py). It is
painted once per map and window size, and cached on one surface, so each
frame only blits that surface and draws the moving parts on top: view cone,
route, objects, drone. The window can be resized or maximized at any time;
resize() lays everything out again for the new size.
"""

import os
import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pygame

import config
import satellite
from weather import WeatherLayer
from motion import cone_field, fade_field
from resources import resource_path
from sidebar import Sidebar, MIN_HEIGHT, aa_circle, make_font
import minimap

IMAGE_DIR = resource_path("images")

# Overlay colors: Google's blue, red, yellow, and white, which read on any terrain.
GOOGLE_BLUE = (26, 115, 232)
GOOGLE_RED = (234, 67, 53)
GOOGLE_YELLOW = (251, 188, 4)
WHITE = (255, 255, 255)
COORD_STRIP = (0, 0, 0, 115)          # see-through black band along the map's edges, under the labels
COORD_TEXT = (240, 242, 245)
COORD_ON = (26, 115, 232)             # the coordinates button's icon while they're shown
COORD_FONT = (9, 16)                  # smallest and largest label size (points): bigger as you zoom in
COORD_FONT_PER_TILE = 0.55            # label size as a share of a tile, between those limits
COORD_MIN_GAP = 6                     # points of space kept between neighbouring labels


def column_label(x: int) -> str:
    """Spreadsheet-style column name for tile column x: 0 -> A, 25 -> Z, 26 -> AA, 27 -> AB, ..."""
    n, name = x + 1, ""
    while n:
        n, r = divmod(n - 1, 26)
        name = chr(ord("A") + r) + name
    return name


def outside_of(outer: pygame.Rect, inner: pygame.Rect) -> list:
    """Up to four rectangles that together cover outer except for inner."""
    inner = inner.clip(outer)
    if inner.width <= 0 or inner.height <= 0:
        return [outer]
    areas = [pygame.Rect(outer.left, outer.top, outer.width, inner.top - outer.top),        # above
             pygame.Rect(outer.left, inner.bottom, outer.width, outer.bottom - inner.bottom),  # below
             pygame.Rect(outer.left, inner.top, inner.left - outer.left, inner.height),     # left
             pygame.Rect(inner.right, inner.top, outer.right - inner.right, inner.height)]   # right
    return [a for a in areas if a.width > 0 and a.height > 0]


def label_step(spacing: float, label_size: float, smallest: int = 1) -> int:
    """
    Label every n-th tile (1, 2, 5, 10, ...) so labels spaced `spacing` apart never overlap,
    and at least every `smallest`-th tile.
    """
    for n in (1, 2, 5, 10, 20, 50, 100):
        if n >= smallest and n * spacing >= label_size:
            return n
    return 100
FOV_COLOR = (66, 133, 244, 100)       # view cone, like the beam on Google Maps' location dot
SELECT_COLOR = GOOGLE_BLUE            # area being dragged
TARGET_COLOR = GOOGLE_RED             # current operator target
QUEUED_TARGET_COLOR = GOOGLE_YELLOW   # queued operator targets
VISITED_COLOR = WHITE                 # tiles the camera has covered
HOVER_COLOR = WHITE                   # tile under the mouse
FILL_ALPHA = 80                       # see-through fill of target, selection, and visited tiles
ROUTE_COLOR = GOOGLE_BLUE             # planned route, like a Google Maps route
ROUTE_CASING = WHITE                  # light edge so the route also reads on dark forest
PIN_DOT = (165, 14, 14)               # dark center of the destination pin
SHADOW_OFFSET = (3, 4)                # pixels at cruise height and a 15 px tile; the sun is in the
                                      # north-west, so shadows fall south-east
SHADOW_ALPHA = 110
TINT_ALPHA = 150                      # opacity of the elevation / probability color layers
SURROUND_SIZE = 32                    # the map is shrunk to this many pixels across, blurred, then enlarged
SURROUND_BLUR = 2                     # blur radius on that tiny picture, in its pixels
SURROUND_DIM = 140                    # brightness of the surround (255 = as bright as the map): darker reads as "off the map"
SURROUND_SHADOW = 12                  # points of soft shadow where the map meets the surround

DRONE_IMAGE_FACING = 90         # direction the drone image faces as drawn (90 = north): its wide side is the front
DRONE_WIDTH_TILES = 1.1         # drone image width, in tiles; height keeps the image's own proportions
ICON_HEIGHT_TILES = 1.75        # height of the person, animal, rock, and "?" icons, in tiles
ROTATION_STEP = 5               # rotated drone images are cached every 5 degrees
# The drone is drawn bigger the higher it flies (closer to the viewer looking down from above):
DRONE_SCALE_LOW = 0.6           # size at lake level...
DRONE_SCALE_HIGH = 1.45         # ...and at DRONE_SCALE_ALTITUDE metres and above
DRONE_SCALE_ALTITUDE = 450.0
DRONE_SCALE_NEAR_GROUND = 0.72  # and smaller still as it comes down to the ground (x this at 0 m above it)
DRONE_SIZE_STEP = 0.03          # sizes are cached in steps of this
# Under the trees: the crowns are drawn over the drone, see-through in leafy patches.
LEAF_NOISE_SIZE = 128           # pixels of the tiling leaf pattern
LEAF_NOISE_PER_TILE = 22        # leaf pattern pixels per map tile (leaves stay put on the map as it moves)
LEAF_ALPHA = (95, 225)          # how much the crowns hide the drone, in gaps and in thick leaves
CONE_DETAIL = 6                 # points per tile the smooth cone is drawn at
# Zoom and pan (Google Maps style): wheel or +/- buttons zoom smoothly, dragging moves the map.
MAX_ZOOM = 3.0                  # closest zoom, times the size that fits the window
ZOOM_SMOOTHING = 0.09           # seconds; zoom glides to its new level instead of jumping
WHEEL_ZOOM_STEP = 1.25          # zoom factor per mouse-wheel notch
BUTTON_ZOOM_STEP = 2.0          # zoom factor per click on + or -
CAMERA_SETTLE = 0.15            # seconds the view must be still before the map is redrawn at full quality
DETAIL_PIXELS = 3_000_000       # the map picture is painted this big (about), so zooming in stays sharp
DETAIL_TILE_RANGE = (8, 48)     # pixels per tile in that picture, smallest and largest
PREVIEW_SHARE = 0.45            # a quick, smaller picture (this share of the detail per tile) shows first
PREVIEW_FADE = 1.5              # seconds: the full-detail picture fades in over the preview (eased)
SEARCHED_DETAIL = 4             # pixels per tile the searched-area mask is drawn at before smoothing
SEARCHED_SOFTNESS = 2           # blur radius in those pixels: rounds off the tile steps at the edge

# Layers the operator can switch on and off (keys in game.py).
VIEWS = ("elevation", "contours", "targets", "searched", "probability", "route")
# Presentation styles (see sim_manager.VIEW_STYLES): each switches a set of layers on.
STYLE_VIEWS = {
    "terrain": {},
    "heatmap": {"probability"},
    "obstacles": {"elevation", "contours"},
    "tactical": {"searched", "route", "targets"},
}
PICTURE_CACHE = 6                     # painted maps kept, so switching between simulations is instant
BLOCKED_COLOR = (217, 48, 37)         # tiles above the drone's ceiling
EXCLUDED_COLOR = (120, 20, 20)        # areas the operator ruled out
LAUNCH_COLOR = (30, 142, 62)
LKP_COLOR = (234, 67, 53)
VIEWS_ON_AT_START = {}
EXCLUSIVE_VIEWS = {"elevation": "probability", "probability": "elevation"}   # both tint the map


def gradient_color(value: float, sharpness: float = 1.5) -> tuple:
    """Blue -> cyan -> green -> yellow -> red for value 0 -> 1, with extra contrast around the middle."""
    value = max(0.0, min(1.0, value))
    if value < 0.5:
        value = 0.5 * math.pow(value * 2, sharpness)
    else:
        value = 1.0 - 0.5 * math.pow((1.0 - value) * 2, sharpness)

    scaled = value * 4.0
    segment = min(int(scaled), 3)
    f = scaled - segment
    if segment == 0:      # blue to cyan
        return (0, int(255 * f), 255)
    if segment == 1:      # cyan to green
        return (0, 255, int(255 * (1 - f)))
    if segment == 2:      # green to yellow
        return (int(255 * f), 255, 0)
    return (255, int(255 * (1 - f)), 0)   # yellow to red


def paint_map(codes, elevation, moisture, tile: int, seed: int, tree_height=None, trails=None) -> tuple:
    """The slow part of drawing a map (numpy only, safe to run on another thread)."""
    rgb = satellite.bake(codes, elevation, moisture, tile, tile, seed=seed,
                         tree_height=tree_height, trails=trails)
    contours = satellite.contour_layer(codes, elevation, tile, tile)
    return rgb, contours


class Renderer:
    def __init__(self, screen: pygame.Surface, map_width: int, map_height: int, sidebar_width: int,
                 ui_scale: float = 1.0, background_bake: bool = False, right_width: int = 0):
        """
        Args:
            sidebar_width: Panel width in points; multiplied by ui_scale.
            ui_scale: Screen DPI scale (1.25 at 125% display scaling), so text and
                controls are drawn sharp and at the same physical size.
            background_bake: Paint new maps on a worker thread so the window never
                freezes; a placeholder shows until the picture is ready.
            right_width: Operator panel width in points on the right of the map (0: none).
        """
        self.right_points = right_width
        self.operator = None          # operator_panel.OperatorPanel, made in resize()
        self.style = "terrain"        # presentation style (see STYLE_VIEWS)
        self.tool_preview = None      # (tiles, color) under the mouse for the current map tool
        self.select_color = None      # color of the box being dragged (None: the default blue)
        self.panel_info = None        # what game.py wants the operator panel to show this frame
        self._pictures = OrderedDict()   # satellite key -> (satellite, contours), most recent last
        self._overlay_cache = {}
        self.map_width = map_width
        self.map_height = map_height
        self.sidebar_points = sidebar_width
        self.ui_scale = ui_scale
        self.probability_map = None   # set by game.py once the last known position is picked
        self.p_max = None
        self.show_hidden_objects = False  # Debug button: show objects the drone hasn't found yet (off at start)
        self.show_coords = True           # letters along the top, numbers down the side (G or the A1 button)
        self._coord_fonts = {}            # label size -> font
        self._coord_labels = {}           # (text, size) -> rendered label, kept between frames
        self.views = {name: name in VIEWS_ON_AT_START for name in VIEWS}

        self.hovered = None    # tile under the mouse, set in update()
        self.frame_dt = 0.0    # seconds since the last frame, set in update()
        self.fps = 0.0         # game.py puts the FPS here so we can show it
        self.mouse_pos = (0, 0)
        self.cone_shade = None   # cone brightness over the map, CONE_DETAIL points per tile, eased over time
        self.cone_view = None    # (brightness block, screen corner, screen size) of the cone this frame, for night lights

        # PBI-10: the map is painted once and saved here. Painted again only when it changes.
        self._satellite = None        # satellite picture of the current map
        self._contours = None         # contour lines of the current map, see-through
        self._satellite_key = None
        self._backdrop = None         # whole window: panel, map, and any tint or contour layer
        self._backdrop_key = None
        # One painter: a quick preview of each new map first, then the full-detail picture.
        self._painter = ThreadPoolExecutor(max_workers=1) if background_bake else None
        self._pending = None          # (satellite key, preview future, full future) while nothing shows yet
        self._refining = None         # (satellite key, full future) while the preview shows
        self._fade = None             # (old map view, start time) while the full picture fades in
        self.weather_layer = WeatherLayer()   # rain, fog or night drawn over the map
        self.map_shown = False                # False while "Loading map…" shows: no weather until the map is there
        self._composite = None        # whole map at full detail with its tint and contour layers
        self._composite_key = None
        self._tint = None             # elevation or probability colors at full detail, see-through
        self._tint_key = None
        self._layer_parts = []        # tint and contours for the part in view, drawn over the weather
        self._layer_key = None
        self._static = None           # panel background and surround (they don't move with the map)
        self._static_key = None
        self._searched_cache = (None, None)   # (key, picture) for the smooth searched-area shade
        self.tile_fills = {}          # (color, size) -> see-through tile-sized surface

        raw_drone = pygame.image.load(os.path.join(IMAGE_DIR, "drone.png"))
        self._drone_aspect = raw_drone.get_height() / raw_drone.get_width()
        self._raw_images = {}         # file name -> image as loaded, scaled from for each zoom level

        # Camera: how far in we are, and which tile is in the middle of the view.
        self.zoom = 1.0
        self.target_zoom = 1.0
        self.zoom_anchor = None       # screen point that stays put while zooming (the mouse, or the middle)
        self.center = (map_width / 2, map_height / 2)
        self._camera_changed_at = -1.0
        self._icon_tile = None
        self.detail_tile = self._detail_tile_for(map_width, map_height)
        self.resize(screen)

    def close(self):
        """Stop the painting thread (call when the game quits)."""
        if self._painter is not None:
            self._painter.shutdown(wait=False, cancel_futures=True)

    # --- Layout ---

    @staticmethod
    def _detail_tile_for(map_width: int, map_height: int) -> int:
        """Pixels per tile for the map picture: about DETAIL_PIXELS in all, so zooming in stays sharp."""
        tile = int(math.sqrt(DETAIL_PIXELS / (map_width * map_height)))
        return max(DETAIL_TILE_RANGE[0], min(DETAIL_TILE_RANGE[1], tile))

    def set_map_size(self, map_width: int, map_height: int):
        """A new map size (chosen on the setup screen): lay out again and zoom back out."""
        self.map_width, self.map_height = map_width, map_height
        self.detail_tile = self._detail_tile_for(map_width, map_height)
        self.zoom = self.target_zoom = 1.0
        self.center = (map_width / 2, map_height / 2)
        self.cone_shade = None
        self._satellite_key = None
        self._composite_key = None
        self.resize(self.screen)

    def resize(self, screen: pygame.Surface):
        """Lay everything out for the window's current size."""
        self.screen = screen
        width, height = screen.get_size()
        panel_w = min(round(self.sidebar_points * self.ui_scale), width // 2)
        right_w = min(round(self.right_points * self.ui_scale), max(0, (width - panel_w) // 2))
        self.right_rect = pygame.Rect(width - right_w, 0, right_w, height)

        # The map fits between the panels at zoom 1 (square tiles); zooming scales it from there.
        area = pygame.Rect(panel_w, 0, width - panel_w - right_w, height)
        self.map_area = area
        self.base_tile = max(4.0, min(area.width / self.map_width, area.height / self.map_height))
        fit = pygame.Rect(0, 0, round(self.base_tile * self.map_width), round(self.base_tile * self.map_height))
        fit.center = area.center
        self.fit_rect = fit           # where the whole map sits at zoom 1

        # On a short window the panel shrinks to fit rather than running off the bottom.
        old_panel = getattr(self, "panel", None)
        self.panel = Sidebar(panel_w, height, min(self.ui_scale, height / MIN_HEIGHT))
        if old_panel is not None:     # keep what the operator was in the middle of choosing
            self.panel.map_size = old_panel.map_size
        if right_w:
            from operator_panel import OperatorPanel
            self.operator = OperatorPanel(right_w, height, width - right_w,
                                          min(self.ui_scale, height / MIN_HEIGHT), keep=self.operator)
        self.debug_button_hb = self.panel.debug_rect     # button hit boxes, used by game.py
        self.pause_button_hb = self.panel.pause_rect
        self.reset_button_hb = self.panel.reset_rect
        self.loading_font = make_font(round(14 * self.ui_scale))

        # Zoom buttons in the top-right corner of the map, like Google Maps.
        u = self.ui_scale
        self.zoom_in_rect = pygame.Rect(0, 0, round(40 * u), round(40 * u))
        self.zoom_in_rect.topright = (area.right - round(16 * u), area.top + round(16 * u))
        self.zoom_out_rect = self.zoom_in_rect.move(0, self.zoom_in_rect.height)
        self.coords_rect = self.zoom_in_rect.move(0, 2 * self.zoom_in_rect.height + round(10 * u))
        self.coords_button_font = make_font(round(12 * u), medium=True)

        self.line_w = max(1, round(self.ui_scale))
        self._icon_tile = None
        self._backdrop_key = None
        self._static_key = None
        self._layout()

    def _layout(self):
        """Place the map for the current zoom and center, and resize what depends on tile size."""
        area = self.map_area
        t = self.base_tile * self.zoom
        self.tile_w = self.tile_h = t
        cx, cy = self.center
        # Keep the map filling the view: the middle can't get closer to an edge than half a view.
        if self.map_width * t <= area.width:
            cx = self.map_width / 2
        else:
            half = area.width / 2 / t
            cx = max(half, min(self.map_width - half, cx))
        if self.map_height * t <= area.height:
            cy = self.map_height / 2
        else:
            half = area.height / 2 / t
            cy = max(half, min(self.map_height - half, cy))
        self.center = (cx, cy)
        self.map_x_offset = area.centerx - cx * t
        self.map_y_offset = area.centery - cy * t
        self.map_rect = pygame.Rect(round(self.map_x_offset), round(self.map_y_offset),
                                    round(self.map_width * t), round(self.map_height * t))
        self.view_rect = self.map_rect.clip(area)   # the part of the map that's on screen

        # While a zoom is gliding, pictures are only resized every 8% (resizing them every frame
        # is slow); once it settles they're resized to fit exactly.
        tolerance = 0.08 if self.zoom != self.target_zoom else 0.01
        if self._icon_tile is None or abs(self._icon_tile - t) > tolerance * t:
            self._scale_icons(t)
        self.route_w = max(3, round(t * 0.25))

    def _image(self, name: str, size: tuple) -> pygame.Surface:
        if name not in self._raw_images:
            self._raw_images[name] = pygame.image.load(os.path.join(IMAGE_DIR, name)).convert_alpha()
        return pygame.transform.smoothscale(self._raw_images[name], (max(1, round(size[0])), max(1, round(size[1]))))

    def _icon(self, name: str, height: float) -> pygame.Surface:
        if name not in self._raw_images:
            self._image(name, (1, 1))
        raw = self._raw_images[name]
        return self._image(name, (height * raw.get_width() / raw.get_height(), height))

    def _scale_icons(self, t: float):
        """Object, drone and shadow pictures at the current tile size."""
        icon_h = t * ICON_HEIGHT_TILES
        person = self._icon("missing_person.png", icon_h)
        self.obj_images = {
            "PERSON": person, "CLIMBER": person, "HIKER": person,
            "SWIMMER": person, "TOURIST": person,
            "ANIMAL": self._icon("animal.png", icon_h),
            "ROCK": self._icon("rock.png", icon_h * 0.8),
        }
        self.question_op = self._icon("question.png", icon_h)
        self.question_tp = self._icon("question.png", icon_h)
        self.question_tp.set_alpha(160)   # partially transparent
        self.icon_shadow = pygame.Surface((max(1, round(t)), max(1, round(t / 2))), pygame.SRCALPHA)
        pygame.draw.ellipse(self.icon_shadow, (0, 0, 0, SHADOW_ALPHA), self.icon_shadow.get_rect())

        drone_w = t * DRONE_WIDTH_TILES
        self.drone = self._image("drone.png", (drone_w, drone_w * self._drone_aspect))
        self.rotated_drones = {}   # angle -> (rotated drone image, its shadow), filled as needed
        self.drone_radius = drone_w / 2   # the heading marker sits just outside this
        self.tile_fills = {}
        self._icon_tile = t

    # --- Camera ---

    def zoom_by(self, factor: float, anchor: tuple = None):
        """Zoom in (factor > 1) or out, gliding there. anchor: screen point to zoom toward."""
        self.target_zoom = max(1.0, min(MAX_ZOOM, self.target_zoom * factor))
        self.zoom_anchor = anchor if anchor is not None and self.map_area.collidepoint(anchor) \
            else self.map_area.center

    def pan_by(self, dx: float, dy: float):
        """Drag the map by (dx, dy) screen pixels."""
        t = self.tile_w
        self.center = (self.center[0] - dx / t, self.center[1] - dy / t)
        self._camera_changed_at = time.perf_counter()
        self._layout()

    def zoom_button_at(self, pos: tuple):
        """+1 over the zoom-in button, -1 over zoom-out, else None."""
        if self.zoom_in_rect.collidepoint(pos):
            return +1
        if self.zoom_out_rect.collidepoint(pos):
            return -1
        return None

    def _set_zoom(self, zoom: float, anchor: tuple):
        """Change the zoom keeping the map point under anchor where it is on screen."""
        ax, ay = anchor
        old_t = self.tile_w
        under = ((ax - self.map_x_offset) / old_t, (ay - self.map_y_offset) / old_t)
        self.zoom = zoom
        new_t = self.base_tile * zoom
        self.center = (under[0] + (self.map_area.centerx - ax) / new_t,
                       under[1] + (self.map_area.centery - ay) / new_t)
        self._camera_changed_at = time.perf_counter()
        self._layout()

    @property
    def camera_moving(self) -> bool:
        return (self.zoom != self.target_zoom
                or time.perf_counter() - self._camera_changed_at < CAMERA_SETTLE)

    # --- Views ---

    def toggle_view(self, name: str):
        """Switch a layer on or off. Elevation and probability colors replace each other."""
        self.views[name] = not self.views[name]
        if self.views[name] and name in EXCLUSIVE_VIEWS:
            self.views[EXCLUSIVE_VIEWS[name]] = False

    def set_style(self, style: str):
        """Switch to a presentation style: its layers on, the others off."""
        if style not in STYLE_VIEWS:
            style = "terrain"
        self.style = style
        for name in VIEWS:
            self.views[name] = name in STYLE_VIEWS[style]

    def toggle_coords(self):
        """Show or hide the coordinate labels along the map's edges."""
        self.show_coords = not self.show_coords

    def coords_button_at(self, pos: tuple) -> bool:
        return self.coords_rect.collidepoint(pos)

    def toggle_debug(self):
        self.show_hidden_objects = not self.show_hidden_objects

    def view_at(self, screen_pos: tuple):
        """Name of the map layer whose row in the panel is under screen_pos, or None."""
        return self.panel.view_at(screen_pos)

    # --- Coordinates ---

    def screen_to_tile(self, screen_pos: tuple):
        """Return the (x, y) tile under a screen position, or None if off the map (or off screen)."""
        if not self.view_rect.collidepoint(screen_pos):
            return None
        x = int((screen_pos[0] - self.map_x_offset) // self.tile_w)
        y = int((screen_pos[1] - self.map_y_offset) // self.tile_h)
        if not (0 <= x < self.map_width and 0 <= y < self.map_height):
            return None
        return (x, y)

    def tile_rect(self, pos: tuple) -> pygame.Rect:
        """Screen rectangle of a tile. Neighbouring tiles share edges exactly (no gaps or overlaps)."""
        x, y = pos
        left = round(self.map_x_offset + x * self.tile_w)
        top = round(self.map_y_offset + y * self.tile_h)
        return pygame.Rect(left, top, round(self.map_x_offset + (x + 1) * self.tile_w) - left,
                           round(self.map_y_offset + (y + 1) * self.tile_h) - top)

    def tile_center(self, pos: tuple) -> tuple:
        """Screen position of the middle of a tile. pos may be fractional (between tiles)."""
        x, y = pos
        return (self.map_x_offset + (x + 0.5) * self.tile_w, self.map_y_offset + (y + 0.5) * self.tile_h)

    # --- Animation ---

    def update(self, dt: float, mouse_pos: tuple):
        self.frame_dt = dt
        self.mouse_pos = mouse_pos
        if self.zoom != self.target_zoom:
            # Glide in log space, so zooming 1x->2x feels as quick as 2x->4x.
            blend = 1 - math.exp(-dt / ZOOM_SMOOTHING) if dt > 0 else 1.0
            z = math.exp(math.log(self.zoom) + (math.log(self.target_zoom) - math.log(self.zoom)) * blend)
            if abs(z - self.target_zoom) < 0.002 * self.target_zoom:
                z = self.target_zoom
            self._set_zoom(z, self.zoom_anchor or self.map_area.center)
        self.hovered = self.screen_to_tile(mouse_pos)

    # --- Drawing ---

    def draw(self, sim, selecting, select_end, lkp=False):
        on_top = self._layers_over_weather(getattr(sim, "weather", "CLEAR"))
        # While zooming or dragging the backdrop changes every frame: draw it straight onto the
        # screen rather than into a kept copy first (that copy is a whole extra window of pixels).
        backdrop = self._get_backdrop(sim.terrain, with_layers=not on_top,
                                      target=self.screen if self.camera_moving else None)
        if backdrop is not self.screen:
            self.screen.blit(backdrop, (0, 0))
        if self._fade is not None:                 # the preview fading out over the full picture
            old, start = self._fade
            done = (time.perf_counter() - start) / PREVIEW_FADE
            if done >= 1:
                self._fade = None
            else:
                eased = done * done * (3 - 2 * done)      # starts and ends gently, no sudden jump
                old.set_alpha(round(255 * (1 - eased)))
                self.screen.blit(old, self.view_rect, self.view_rect)

        self.screen.set_clip(self.view_rect)   # zoomed in, the map runs past the window: keep it off the panel
        weather = getattr(sim, "weather", "CLEAR") if self.map_shown else "CLEAR"   # none until the map shows
        if self._layers_over_weather(weather):
            # An elevation or probability layer is on: the weather goes under it, so its colors
            # stay bright, and the drone and markers go on top as usual.
            if sim.mission and weather == "NIGHT":
                self._draw_smooth_fov(sim, sim.terrain)      # where the drone's light goes (draws nothing at night)
            self.weather_layer.draw_ground(self.screen, self, sim, weather)
            if weather == "FOG":
                self.weather_layer.draw_air(self.screen, self, weather)
            self._draw_layers(sim.terrain)
            self._draw_overlays(sim)
            self._draw_mission(sim, cone=weather != "NIGHT")
            if sim.mission:
                self._draw_drone(sim)
            if weather == "RAIN":
                self.weather_layer.draw_air(self.screen, self, weather)
        else:
            self._draw_overlays(sim)
            self._draw_mission(sim)
            self.weather_layer.draw_ground(self.screen, self, sim, weather)   # under the drone
            if sim.mission:
                self._draw_drone(sim)
            self.weather_layer.draw_air(self.screen, self, weather)           # rain and fog over it

        self._draw_markers(sim, lkp)
        self._draw_tool_preview()
        self._draw_select(selecting, select_end)
        if self.hovered is not None:
            pygame.draw.rect(self.screen, HOVER_COLOR, self.tile_rect(self.hovered), 1)
        self.screen.set_clip(None)
        if self.show_coords:
            self._draw_coordinates()
        self._draw_zoom_control()
        self._draw_coords_button()
        self._draw_notice(sim)

        self.panel.draw(self.screen, None if lkp else sim.status(), self.fps, sim.paused,
                        self.show_hidden_objects, self.views, self.mouse_pos, waiting_for_lkp=lkp,
                        mission_summary=sim.mission_summary,
                        person=None if lkp else sim.person_label(),
                        elapsed_hours=None if lkp else sim.hours_since_seen,
                        setup_person_type=sim.person_type if lkp else None,
                        elapsed_minutes=sim.elapsed_minutes if lkp else None,
                        setup_map_size=getattr(sim, "requested_size", None) if lkp else None,
                        setup_landscape=getattr(sim, "requested_landscape", None) if lkp else None,
                        setup_weather=getattr(sim, "weather", None) if lkp else None,
                        weather=None if lkp else getattr(sim, "weather", None),
                        ready_to_start=(sim.mission is not None and sim.paused and not sim.started
                                        and sim.mission_summary is None))
        if self.operator is not None and self.panel_info is not None:
            self.operator.draw(self.screen, self.panel_info, self.mouse_pos)

    def _draw_mission(self, sim, cone: bool = True):
        """Searched area, targets, camera cone, route, path flown and objects."""
        if not sim.mission:
            return
        if self.views["searched"]:
            self._draw_searched(sim.mission.searched)
        if self.views["targets"]:
            self._fill_tiles(sim.targets, QUEUED_TARGET_COLOR)
            if sim.current_target is not None:
                self._fill_tiles([sim.current_target], TARGET_COLOR)
        if cone:
            self._draw_smooth_fov(sim, sim.terrain)
        if self.views["route"]:
            self._draw_route(sim)
        if sim.mission_summary is not None:
            self._draw_traveled_path(sim.mission_summary["traveled_path"])
        self._draw_objects(sim.mission)

    # --- Map picture (cached) ---

    def _get_backdrop(self, terrain, with_layers: bool = True, target=None) -> pygame.Surface:
        """
        Panel, surround and the visible part of the map (satellite plus any tint or contour
        layer). The map picture is painted once, big, and the part in view is scaled to the
        screen: quickly while zooming or dragging, smoothly once the view is still.
        Given a target (the screen, while the camera moves), it's drawn there and not kept.
        """
        satellite_key = (id(terrain), terrain.version, id(terrain.terrain), self.detail_tile)
        if self._refining is not None:
            self._finish_refining(satellite_key)
        if satellite_key != self._satellite_key and not self._paint_satellite(terrain, satellite_key):
            self.map_shown = False
            return self._placeholder_backdrop()
        self.map_shown = True

        composite = self._get_composite(terrain, satellite_key, with_layers)
        static = self._get_static(satellite_key)
        quality = "fast" if self.camera_moving else "smooth"
        key = (self._composite_key, self._static_key, self.map_x_offset, self.map_y_offset,
               self.tile_w, quality)
        if target is not None:
            # Only around the map: the map is drawn over the rest straight after.
            inside = self.view_rect.inflate(-2, -2)
            for area in outside_of(target.get_rect(), inside):
                target.blit(static, area, area)
            self._draw_map_frame(target, composite, quality)
            self._backdrop_key = None           # what's kept is out of date now
            return target
        if key != self._backdrop_key:
            backdrop = static.copy()
            self._draw_map_frame(backdrop, composite, quality)
            self._backdrop = backdrop
            self._backdrop_key = key
        return self._backdrop

    def _draw_map_frame(self, target, composite, quality: str):
        """The part of the map in view, its thin edge, and the panel's shadow falling on it."""
        self._blit_map_layer(target, composite, composite.get_width() / self.map_width,
                             smooth=quality == "smooth")
        target.set_clip(self.map_area)   # zoomed in, the map's edge can be under the panel: don't draw it there
        pygame.draw.rect(target, (0, 0, 0), self.map_rect.inflate(2, 2), 1)   # thin edge around the map
        target.set_clip(None)
        self.panel.draw_shadow(target)

    def _blit_map_layer(self, target, picture, px_per_tile: float, smooth: bool):
        """Draw the on-screen part of a whole-map picture (px_per_tile pixels per tile) onto target."""
        part = self._map_layer_part(picture, px_per_tile, smooth)
        if part is None:
            return
        scaled, corner = part
        clip = target.get_clip()
        target.set_clip(self.view_rect)
        target.blit(scaled, corner)
        target.set_clip(clip)

    def _map_layer_part(self, picture, px_per_tile: float, smooth: bool):
        """The on-screen part of a whole-map picture, scaled to the screen: (picture, corner) or None."""
        view = self.view_rect
        if view.width <= 0 or view.height <= 0:
            return None
        s = px_per_tile / self.tile_w            # picture pixels per screen pixel
        src = pygame.Rect(math.floor((view.left - self.map_x_offset) * s),
                          math.floor((view.top - self.map_y_offset) * s), 0, 0)
        src.width = math.ceil((view.right - self.map_x_offset) * s) - src.left
        src.height = math.ceil((view.bottom - self.map_y_offset) * s) - src.top
        src = src.clip(picture.get_rect())
        if src.width <= 0 or src.height <= 0:
            return None
        dest = pygame.Rect(round(self.map_x_offset + src.left / s), round(self.map_y_offset + src.top / s),
                           max(1, round(src.width / s)), max(1, round(src.height / s)))
        part = picture.subsurface(src)
        scaled = (pygame.transform.smoothscale(part, dest.size) if smooth
                  else pygame.transform.scale(part, dest.size))
        return scaled, dest.topleft

    def _tint_choice(self):
        """Which color layer is on: "elevation", "probability" or None."""
        if self.views["elevation"]:
            return "elevation"
        return None   # the probability map is live: drawn as its own overlay (_draw_belief)

    def _layers_over_weather(self, weather: str) -> bool:
        """True when weather is showing and a color or contour layer is on: those are drawn over the weather."""
        return weather != "CLEAR" and (self._tint_choice() is not None or self.views["contours"]
                                       or self.views["probability"])

    def _get_tint(self, terrain, tint) -> pygame.Surface:
        """The elevation or probability colors over the whole map, at full detail (see-through)."""
        key = (self._satellite_key, tint, id(self.probability_map))
        if key != self._tint_key:
            if tint == "elevation":
                low, high = config.MIN_ELEVATION, config.MAX_ELEVATION
                self._tint = self._tint_layer(terrain.elevation, lambda e: (e - low) / (high - low))
            else:
                p_max = self.p_max or 1.0
                self._tint = self._tint_layer(self.probability_map, lambda p: p / p_max)
            self._tint_key = key
        return self._tint

    def _get_composite(self, terrain, satellite_key, with_layers: bool = True) -> pygame.Surface:
        """
        The whole map at full detail: satellite, plus the elevation or probability tint and
        contours (unless with_layers is False: then they're drawn over the weather instead).
        """
        tint = self._tint_choice() if with_layers else None
        contours = self.views["contours"] and with_layers
        tactical = self.style == "tactical"
        key = (satellite_key, tint, id(self.probability_map), contours, tactical,
               terrain.max_altitude if tactical else None)
        if key != self._composite_key:
            base = self._satellite
            if tactical:   # minimal look: flat ground and obstacles instead of the satellite picture
                small = pygame.surfarray.make_surface(minimap.tactical_rgb(terrain).swapaxes(0, 1))
                base = pygame.transform.scale(small, self._satellite.get_size()).convert()
            if tint is None and not contours:
                composite = base
            else:
                composite = base.copy()
                if tint is not None:
                    composite.blit(self._get_tint(terrain, tint), (0, 0))
                if contours:
                    composite.blit(self._contours, (0, 0))
            self._composite = composite
            self._composite_key = key
        return self._composite

    def _draw_layers(self, terrain):
        """The color and contour layers for the part of the map in view, drawn over the weather."""
        tint = self._tint_choice()
        quality = "fast" if self.camera_moving else "smooth"
        key = (self._satellite_key, tint, id(self.probability_map), self.views["contours"],
               self.map_x_offset, self.map_y_offset, self.tile_w, quality, self.view_rect.size)
        if key != self._layer_key:
            self._layer_parts = []
            px_per_tile = self._satellite.get_width() / self.map_width
            if tint is not None:
                part = self._map_layer_part(self._get_tint(terrain, tint), px_per_tile,
                                            quality == "smooth")
                if part is not None:
                    # See-through per pixel rather than as a whole: pygame blends that about 3x faster.
                    colors = part[0].convert_alpha()
                    colors.set_alpha(255)                    # blend per pixel only (None would stop blending)
                    pygame.surfarray.pixels_alpha(colors)[:] = TINT_ALPHA
                    self._layer_parts.append((colors, part[1]))
            if self.views["contours"]:
                part = self._map_layer_part(self._contours, px_per_tile, quality == "smooth")
                if part is not None:
                    self._layer_parts.append(part)
            self._layer_key = key
        clip = self.screen.get_clip()
        self.screen.set_clip(self.view_rect)
        for picture, corner in self._layer_parts:
            self.screen.blit(picture, corner)
        self.screen.set_clip(clip)

    def _get_static(self, satellite_key) -> pygame.Surface:
        """Panel background and the blurred surround: these don't move when the map zooms or pans."""
        key = (satellite_key, self.screen.get_size())
        if key != self._static_key:
            static = pygame.Surface(self.screen.get_size()).convert()
            self.panel.draw_static(static)
            self._draw_surround(static)
            self._static = static
            self._static_key = key
        return self._static

    def _paint_satellite(self, terrain, key) -> bool:
        """
        Make the satellite picture for key. Returns False if nothing can be shown yet.
        On the worker thread, a quick, smaller preview is painted first and shows as soon as
        it's ready (in about a fifth of the time); the full-detail picture is painted next and
        replaces it when that's done (see _finish_refining).
        """
        if key in self._pictures:                     # painted before (e.g. another simulation's map)
            self._cancel_painting()
            self._pictures.move_to_end(key)
            self._install_surfaces(*self._pictures[key], key)
            return True
        if self._painter is None:
            self._install_picture(paint_map(terrain.terrain, terrain.elevation, terrain.moisture,
                                            self.detail_tile, terrain.texture_seed,
                                            getattr(terrain, "tree_height", None) or None,
                                            getattr(terrain, "trails", None)), key)
            return True
        if self._pending is None or self._pending[0] != key:
            self._cancel_painting()
            tree_height = getattr(terrain, "tree_height", None)
            grids = (np.array(terrain.terrain), np.array(terrain.elevation), np.array(terrain.moisture))
            extras = (terrain.texture_seed, np.array(tree_height) if tree_height else None,
                      [list(path) for path in getattr(terrain, "trails", None) or []])
            preview_tile = max(DETAIL_TILE_RANGE[0], round(self.detail_tile * PREVIEW_SHARE))
            preview = (self._painter.submit(paint_map, *grids, preview_tile, *extras)
                       if preview_tile < self.detail_tile else None)
            full = self._painter.submit(paint_map, *grids, self.detail_tile, *extras)
            self._pending = (key, preview, full)
        _, preview, full = self._pending
        if full.done():
            self._pending = None
            self._install_picture(full.result(), key)
            return True
        if preview is not None and preview.done():
            self._pending = None
            self._refining = (key, full)
            self._install_picture(preview.result(), key)
            return True
        return False

    def _finish_refining(self, key):
        """Swap the full-detail picture in for the preview once it's painted (or drop it if the map changed)."""
        refining_key, full = self._refining
        if refining_key != key:
            full.cancel()
            self._refining = None
        elif full.done():
            self._refining = None
            if self._backdrop is not None:
                self._fade = (self._backdrop.copy(), time.perf_counter())
            self._install_picture(full.result(), key)

    def _cancel_painting(self):
        """Stop waiting for pictures of a map that's been replaced (a job already running still finishes)."""
        jobs = list(self._pending[1:]) if self._pending else []
        if self._refining:
            jobs.append(self._refining[1])
        for job in jobs:
            if job is not None:
                job.cancel()
        self._pending = self._refining = None

    def _install_picture(self, result, key):
        """Use a painted (rgb, contour alpha) picture as the map, and redraw everything made from it."""
        rgb, alpha = result
        picture = pygame.surfarray.make_surface(rgb.swapaxes(0, 1)).convert()
        contours = pygame.Surface(picture.get_size(), pygame.SRCALPHA)
        contours.fill(satellite.CONTOUR_COLOR)
        pygame.surfarray.pixels_alpha(contours)[:] = alpha.swapaxes(0, 1)
        if self._refining is None and self._pending is None:     # the full-detail picture: keep it
            self._pictures[key] = (picture, contours)
            self._pictures.move_to_end(key)
            while len(self._pictures) > PICTURE_CACHE:
                self._pictures.popitem(last=False)
        self._install_surfaces(picture, contours, key)

    def _install_surfaces(self, picture, contours, key):
        self._satellite = picture
        self._contours = contours
        self._satellite_key = key
        self._composite_key = None
        self._tint_key = None         # the preview and full picture share a key but not a size
        self._layer_key = None
        self._static_key = None
        self._backdrop_key = None

    def _placeholder_backdrop(self) -> pygame.Surface:
        """Shown while a new map is being painted: the panel and "Loading map…"."""
        backdrop = pygame.Surface(self.screen.get_size()).convert()
        self.panel.draw_static(backdrop)
        label = self.loading_font.render("Loading map…", True, (189, 193, 198))
        backdrop.blit(label, label.get_rect(center=self.map_area.center))
        self.panel.draw_shadow(backdrop)
        self._backdrop_key = None
        return backdrop

    def _draw_surround(self, backdrop: pygame.Surface):
        """
        When the window isn't the map's shape (fullscreen, maximized, or resized), fill
        the space around the map with a blurred, dimmed copy of the map instead of
        leaving empty bars. Blurring a shrunken copy and enlarging it is fast and soft.
        """
        area, fit = self.map_area, self.fit_rect
        if fit.contains(area):
            return
        # Shrink to a fixed tiny size, so the blur is just as strong on a big or high-DPI screen.
        shrink = SURROUND_SIZE / max(fit.width, fit.height)
        small = (max(2, round(fit.width * shrink)), max(2, round(fit.height * shrink)))
        blurred = pygame.transform.smoothscale(self._satellite, small)
        if hasattr(pygame.transform, "gaussian_blur"):          # pygame-ce; plain pygame skips this step
            blurred = pygame.transform.gaussian_blur(blurred, SURROUND_BLUR)
        # Enlarge until it covers the whole area, keeping the map's proportions.
        grow = max(area.width / fit.width, area.height / fit.height)
        cover = pygame.Rect(0, 0, math.ceil(fit.width * grow), math.ceil(fit.height * grow))
        cover.center = area.center
        blurred = pygame.transform.smoothscale(blurred, cover.size)
        blurred.fill((SURROUND_DIM,) * 3, special_flags=pygame.BLEND_RGB_MULT)
        backdrop.set_clip(area)
        backdrop.blit(blurred, cover.topleft)
        # A soft shadow around the map lifts it off the surround (the map is drawn over its middle).
        reach = max(1, round(SURROUND_SHADOW * self.ui_scale))
        for i in range(reach, 0, -1):
            alpha = round(70 * (1 - i / reach) ** 2)
            rect = fit.inflate(2 * i, 2 * i)
            ring = pygame.Surface(rect.size, pygame.SRCALPHA)
            pygame.draw.rect(ring, (0, 0, 0, alpha), ring.get_rect(), border_radius=i)
            backdrop.blit(ring, rect.topleft)
        backdrop.set_clip(None)
        
    def _draw_notice(self, sim):
        """A short message for the operator in a dark rounded box near the bottom of the map (fades out)."""
        notice = sim.current_notice() if hasattr(sim, "current_notice") else None
        if notice is None:
            return
        text, left = notice
        u = self.ui_scale
        label = self.loading_font.render(text, True, WHITE)
        box = label.get_rect().inflate(round(32 * u), round(20 * u))
        box.midbottom = (self.map_area.centerx, self.map_area.bottom - round(24 * u))
        card = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(card, (50, 52, 55, 235), card.get_rect(), border_radius=round(8 * u))
        card.blit(label, label.get_rect(center=card.get_rect().center))
        card.set_alpha(round(255 * min(1.0, left / 0.4)))   # fades over the last 0.4 s
        self.screen.blit(card, box)

    def coord_font_size(self) -> int:
        """Label size for the current tile size: small on a big map, growing as you zoom in."""
        u = self.ui_scale
        return round(max(COORD_FONT[0] * u, min(COORD_FONT[1] * u, COORD_FONT_PER_TILE * self.tile_w)))

    def _coord_font(self, size: int) -> pygame.font.Font:
        font = self._coord_fonts.get(size)
        if font is None:
            font = self._coord_fonts[size] = make_font(size, medium=True)
        return font

    def _coord_label(self, text: str, size: int) -> pygame.Surface:
        label = self._coord_labels.get((text, size))
        if label is None:
            if len(self._coord_labels) > 2000:            # sizes change with zoom: don't keep them all
                self._coord_labels.clear()
            label = self._coord_labels[(text, size)] = self._coord_font(size).render(text, True, COORD_TEXT)
        return label

    def coordinate_bands(self) -> tuple:
        """(top band, side band) rects: see-through strips along the top and left of the map in view."""
        view, u = self.view_rect, self.ui_scale
        font = self._coord_font(self.coord_font_size())
        top_h = font.get_height() + round(6 * u)
        side_w = font.size(str(self.map_height))[0] + round(10 * u)
        top = pygame.Rect(view.left, view.top, view.width, top_h)
        side = pygame.Rect(view.left, view.top + top_h, side_w, max(0, view.height - top_h))
        return top, side

    def coordinate_labels(self) -> tuple:
        """
        The coordinate labels in view, as (columns, rows): lists of (text, screen position along
        the edge), each over the middle of its column or row. Every column or row is labelled
        at the closest zoom, else every 2nd, 5th, 10th, ... so the labels never overlap. Labels
        that would land in the top-left corner, where the two bands meet, are left out.
        """
        view, t, u = self.view_rect, self.tile_w, self.ui_scale
        font = self._coord_font(self.coord_font_size())
        top, side = self.coordinate_bands()
        gap = COORD_MIN_GAP * u
        columns, rows = [], []
        widest = font.size(column_label(self.map_width - 1))[0]
        # Every 2nd column and row, so it doesn't look cluttered; every one only at the closest zoom.
        smallest = 1 if self.zoom >= MAX_ZOOM * 0.99 else 2
        step = label_step(t, widest + gap, smallest)
        first = max(0, math.floor((view.left - self.map_x_offset) / t))
        last = min(self.map_width - 1, math.ceil((view.right - self.map_x_offset) / t))
        for x in range(first - first % step, last + 1, step):
            cx = round(self.map_x_offset + (x + 0.5) * t)
            half = font.size(column_label(x))[0] / 2
            if side.right + half <= cx and cx + half <= view.right:
                columns.append((column_label(x), cx))
        step = label_step(t, font.get_height() + gap / 2, smallest)
        first = max(0, math.floor((view.top - self.map_y_offset) / t))
        last = min(self.map_height - 1, math.ceil((view.bottom - self.map_y_offset) / t))
        half = font.get_height() / 2
        for y in range(first, last + 1):
            if y and (y + 1) % step:                 # 1, then every step-th row: 5, 10, ... or 2, 4, ...
                continue
            cy = round(self.map_y_offset + (y + 0.5) * t)
            if top.bottom + half <= cy and cy + half <= view.bottom:
                rows.append((str(y + 1), cy))
        return columns, rows

    def _draw_coordinates(self):
        """
        Column letters along the top of the map and row numbers down its left side, on
        see-through black bands at the edges of the view. The labels slide, spread out and
        grow with the map when it's moved or zoomed (see coordinate_labels).
        """
        view, u = self.view_rect, self.ui_scale
        if view.width <= 0 or view.height <= 0:
            return
        top, side = self.coordinate_bands()
        for rect in (top, side):
            if rect.width > 0 and rect.height > 0:
                band = pygame.Surface(rect.size, pygame.SRCALPHA)
                band.fill(COORD_STRIP)
                self.screen.blit(band, rect)
        size = self.coord_font_size()
        tick, line = max(2, round(3 * u)), max(1, round(u))
        columns, rows = self.coordinate_labels()
        for text, cx in columns:
            label = self._coord_label(text, size)
            self.screen.blit(label, label.get_rect(center=(cx, top.centery)))
            pygame.draw.line(self.screen, COORD_TEXT, (cx, top.bottom), (cx, top.bottom + tick - 1), line)
        for text, cy in rows:
            label = self._coord_label(text, size)
            self.screen.blit(label, label.get_rect(center=(side.centerx, cy)))
            pygame.draw.line(self.screen, COORD_TEXT, (side.right, cy), (side.right + tick - 1, cy), line)

    def _draw_coords_button(self):
        """White rounded button under the zoom buttons, marked "A1"; blue while coordinates show."""
        u = self.ui_scale
        box, radius = self.coords_rect, round(8 * u)
        shade = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(shade, (0, 0, 0, 60), shade.get_rect(), border_radius=radius)
        self.screen.blit(shade, box.move(0, round(2 * u)).topleft)
        pygame.draw.rect(self.screen, WHITE, box, border_radius=radius)
        if box.collidepoint(self.mouse_pos):
            pygame.draw.rect(self.screen, (241, 243, 244), box.inflate(-round(6 * u), -round(6 * u)),
                             border_radius=round(6 * u))
        color = COORD_ON if self.show_coords else (60, 64, 67)
        text = self.coords_button_font.render("A1", True, color)
        self.screen.blit(text, text.get_rect(center=box.center))
        pygame.draw.rect(self.screen, (218, 220, 224), box, max(1, round(u)), border_radius=radius)

    def _draw_zoom_control(self):
        """+ and - buttons stacked in one rounded white box, like Google Maps."""
        u = self.ui_scale
        box = self.zoom_in_rect.union(self.zoom_out_rect)
        radius = round(8 * u)
        shadow = box.move(0, round(2 * u))
        shade = pygame.Surface(shadow.size, pygame.SRCALPHA)
        pygame.draw.rect(shade, (0, 0, 0, 60), shade.get_rect(), border_radius=radius)
        self.screen.blit(shade, shadow.topleft)
        pygame.draw.rect(self.screen, WHITE, box, border_radius=radius)
        for rect, sign in ((self.zoom_in_rect, +1), (self.zoom_out_rect, -1)):
            limit = (self.target_zoom >= MAX_ZOOM) if sign > 0 else (self.target_zoom <= 1.0)
            if rect.collidepoint(self.mouse_pos) and not limit:
                hover = rect.inflate(-round(6 * u), -round(6 * u))
                pygame.draw.rect(self.screen, (241, 243, 244), hover, border_radius=round(6 * u))
            color = (200, 202, 206) if limit else (60, 64, 67)
            cx, cy = rect.center
            arm, w = round(7 * u), max(2, round(2 * u))
            pygame.draw.line(self.screen, color, (cx - arm, cy), (cx + arm, cy), w)
            if sign > 0:
                pygame.draw.line(self.screen, color, (cx, cy - arm), (cx, cy + arm), w)
        divider_y = self.zoom_in_rect.bottom
        pygame.draw.line(self.screen, (218, 220, 224), (box.left + round(8 * u), divider_y),
                         (box.right - round(8 * u), divider_y), max(1, round(u)))
        pygame.draw.rect(self.screen, (218, 220, 224), box, max(1, round(u)), border_radius=radius)

    def _tint_layer(self, values, to_unit) -> pygame.Surface:
        """
        See-through color layer over the map: each tile's value (0-1 after to_unit)
        becomes a gradient color, smoothly blended between tiles.
        """
        colors = np.array([[gradient_color(to_unit(v)) for v in row] for row in values], dtype=np.uint8)
        small = pygame.surfarray.make_surface(colors.swapaxes(0, 1))
        layer = pygame.transform.smoothscale(small, self._satellite.get_size())
        layer.set_alpha(TINT_ALPHA)
        return layer

    # --- Overlays ---

    def _tile_fill(self, color: tuple, size: tuple) -> pygame.Surface:
        key = (color, size)
        if key not in self.tile_fills:
            fill = pygame.Surface(size, pygame.SRCALPHA)
            fill.fill((*color[:3], FILL_ALPHA))
            self.tile_fills[key] = fill
        return self.tile_fills[key]

    def _draw_searched(self, cells):
        """
        Shade the tiles the camera has covered as one smooth area with soft, rounded
        edges instead of tile squares. The picture only changes when a tile is added
        (or the window is resized), so it is cached between frames.
        """
        if not cells:
            return
        key = (len(cells), self.map_width, self.map_height)
        cached_key, picture = self._searched_cache
        if cached_key != key:
            d = SEARCHED_DETAIL
            mask = np.zeros((self.map_width, self.map_height), dtype=np.uint8)   # [x, y], like surfarray
            xs, ys = zip(*cells)
            mask[list(xs), list(ys)] = FILL_ALPHA
            small = pygame.Surface((self.map_width * d, self.map_height * d), pygame.SRCALPHA)
            small.fill((*VISITED_COLOR, 0))
            alpha = pygame.surfarray.pixels_alpha(small)
            alpha[:] = np.repeat(np.repeat(mask, d, axis=0), d, axis=1)
            del alpha                                    # unlock the surface
            if hasattr(pygame.transform, "gaussian_blur"):   # pygame-ce
                small = pygame.transform.gaussian_blur(small, SEARCHED_SOFTNESS)
            else:                                        # plain pygame: shrink and enlarge to soften
                small = pygame.transform.smoothscale(
                    pygame.transform.smoothscale(small, (self.map_width * 2, self.map_height * 2)),
                    (self.map_width * d, self.map_height * d))
            picture = small
            self._searched_cache = (key, picture)
        self._blit_map_layer(self.screen, picture, SEARCHED_DETAIL, smooth=not self.camera_moving)

    def _fill_tiles(self, cells, color: tuple, outline: bool = True):
        """Shade tiles with a see-through color, optionally with a solid edge."""
        for cell in cells:
            rect = self.tile_rect(cell)
            self.screen.blit(self._tile_fill(color, rect.size), rect)
            if outline:
                pygame.draw.rect(self.screen, color, rect, 1)

    def _draw_select(self, selecting, select_end):
        """The box the operator is dragging: see-through fill and a solid edge around it."""
        if selecting is None:
            return
        color = self.select_color or SELECT_COLOR
        (sx, sy), (ex, ey) = selecting, select_end
        sx, ex = sorted((sx, ex))
        sy, ey = sorted((sy, ey))
        box = self.tile_rect((sx, sy)).union(self.tile_rect((ex, ey)))
        fill = pygame.Surface(box.size, pygame.SRCALPHA)
        fill.fill((*color[:3], FILL_ALPHA))
        self.screen.blit(fill, box)
        pygame.draw.rect(self.screen, WHITE, box.inflate(2 * self.line_w, 2 * self.line_w), self.line_w)
        pygame.draw.rect(self.screen, color, box, 2 * self.line_w)

    # --- Live overlays: probability, obstacles, exclusions, markers ---

    def _tile_layer(self, key, make, smooth: bool):
        """A one-pixel-per-tile RGBA picture (cached by key), stretched over the map."""
        cached = self._overlay_cache.get(make.__name__)
        if cached is None or cached[0] != key:
            rgba = make()
            small = pygame.Surface((rgba.shape[1], rgba.shape[0]), pygame.SRCALPHA)
            pygame.surfarray.pixels3d(small)[:] = rgba[..., :3].swapaxes(0, 1)
            pygame.surfarray.pixels_alpha(small)[:] = rgba[..., 3].swapaxes(0, 1)
            cached = self._overlay_cache[make.__name__] = (key, small)
        self._blit_map_layer(self.screen, cached[1], 1, smooth=smooth and not self.camera_moving)

    def _draw_overlays(self, sim):
        """The live probability heatmap, tiles above the ceiling, and excluded areas."""
        terrain, belief = sim.terrain, getattr(sim, "belief", None)
        if self.views["probability"] and belief is not None:
            def heat():
                p = belief.p
                top = p.max() or 1.0
                rgba = np.zeros(p.shape + (4,), dtype=np.uint8)
                rgba[..., :3] = minimap.gradient(np.sqrt(p / top))
                rgba[..., 3] = np.where(p > 0, TINT_ALPHA, 0)
                return rgba
            self._tile_layer((id(belief), belief.version), heat, smooth=True)
        elif self.views["probability"] and self.probability_map is not None:
            def prior():
                p = np.array(self.probability_map, dtype=float)
                top = p.max() or 1.0
                rgba = np.zeros(p.shape + (4,), dtype=np.uint8)
                rgba[..., :3] = minimap.gradient(np.sqrt(p / top))
                rgba[..., 3] = np.where(p > 0, TINT_ALPHA, 0)
                return rgba
            self._tile_layer((id(self.probability_map),), prior, smooth=True)
        # Obstacles: in the obstacle and tactical styles every blocked tile; otherwise only the
        # ones a lowered ceiling added (peaks already look like peaks).
        if hasattr(terrain, "blocked_mask"):
            def blocked():
                mask = terrain.blocked_mask()
                if self.style not in ("obstacles", "tactical"):
                    from target_identifier import BLOCKING_TILES
                    codes = np.array(terrain.terrain).reshape(terrain.height, terrain.width)
                    mask = mask & ~np.isin(codes, list(BLOCKING_TILES))
                rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
                rgba[..., :3] = BLOCKED_COLOR
                rgba[..., 3] = np.where(mask, 150 if self.style == "obstacles" else 110, 0)
                return rgba
            self._tile_layer((id(terrain), terrain.version, terrain.max_altitude, self.style), blocked, smooth=False)
        if belief is not None and belief.excluded.any():
            def excluded():
                rgba = np.zeros(belief.excluded.shape + (4,), dtype=np.uint8)
                rgba[..., :3] = EXCLUDED_COLOR
                rgba[..., 3] = np.where(belief.excluded, 150, 0)
                return rgba
            self._tile_layer((id(belief), belief.version, "x"), excluded, smooth=False)
            self._hatch(belief.excluded)

    def _hatch(self, mask):
        """Diagonal hatching over masked tiles in view (excluded areas read as crossed out)."""
        if self.tile_w < 6:
            return
        view = self.view_rect
        x0 = max(0, int((view.left - self.map_x_offset) // self.tile_w))
        x1 = min(self.map_width, int((view.right - self.map_x_offset) // self.tile_w) + 1)
        y0 = max(0, int((view.top - self.map_y_offset) // self.tile_h))
        y1 = min(self.map_height, int((view.bottom - self.map_y_offset) // self.tile_h) + 1)
        ys, xs = np.nonzero(mask[y0:y1, x0:x1])
        for x, y in zip(xs + x0, ys + y0):
            r = self.tile_rect((x, y))
            pygame.draw.line(self.screen, (255, 235, 235), r.bottomleft, r.topright, self.line_w)

    def _draw_markers(self, sim, setup: bool):
        """The launch point (H) and the last known position (ring)."""
        config = getattr(sim, "config", None)
        launch = config.launch if (setup and config is not None) else (sim.start if sim.mission else None)
        r = max(4, self.tile_w * 0.42)
        if launch is not None:
            c = self.tile_center(launch)
            aa_circle(self.screen, WHITE, c, r + self.line_w)
            aa_circle(self.screen, LAUNCH_COLOR, c, r)
            font = self._coord_font(max(8, round(r * 1.3)))
            h = font.render("H", True, WHITE)
            self.screen.blit(h, h.get_rect(center=(round(c[0]), round(c[1]))))
        if sim.mission is not None and sim.lkp is not None and sim.lkp != launch:
            c = self.tile_center(sim.lkp)
            pygame.draw.circle(self.screen, WHITE, c, r + 2 * self.line_w, 2 * self.line_w)
            pygame.draw.circle(self.screen, LKP_COLOR, c, r, 2 * self.line_w)

    def _draw_tool_preview(self):
        """Outline of the tiles the current map tool would change, in the tool's color."""
        if not self.tool_preview:
            return
        tiles, color = self.tool_preview
        for tile in tiles:
            pygame.draw.rect(self.screen, color, self.tile_rect(tile), max(1, self.line_w))

    def _draw_smooth_fov(self, sim, terrain):
        """
        Shade the view cone from the drone's drawn position and angle, so it glides and
        turns with the drone. The cone is a smooth shape with clean edges (not tile
        squares), worked out at CONE_DETAIL points per tile. Each point eases toward its
        target (quick to light up, slow to fade, leaving a soft trail), and the beam dims
        toward its far end. Drawing only: scanning still uses mission.last_fov.
        """
        d = CONE_DETAIL
        shape = (terrain.height * d, terrain.width * d)
        if self.cone_shade is None or self.cone_shade.shape != shape:
            self.cone_shade = np.zeros(shape)

        pos = sim.drone_draw_pos()
        reach = 7                                       # cone depth plus a margin, in tiles
        left, top = max(0, int(pos[0]) - reach), max(0, int(pos[1]) - reach)
        right = min(terrain.width, int(pos[0]) + reach + 2)
        bottom = min(terrain.height, int(pos[1]) + reach + 2)
        target = np.zeros(shape)
        target[top * d:bottom * d, left * d:right * d] = cone_field(
            pos, sim.drone.angle, left, top, right - left, bottom - top, d,
            depth=getattr(sim.mission, "view_depth", 5))     # shorter in fog and at night

        night = getattr(sim, "weather", "CLEAR") == "NIGHT" and self.map_shown
        # At night the drone's light is the cone: it follows the drone exactly, without the fading trail.
        shade = target if night else fade_field(self.cone_shade, target, self.frame_dt)
        shade[shade < 0.004] = 0.0
        self.cone_shade = shade

        rows = np.flatnonzero(shade.any(axis=1))
        cols = np.flatnonzero(shade.any(axis=0))
        self.cone_view = None
        if not len(rows):
            return
        # Whole tiles around the lit area, so the picture lines up with the map.
        t0, t1 = rows[0] // d, rows[-1] // d + 1
        l0, l1 = cols[0] // d, cols[-1] // d + 1
        block = shade[t0 * d:t1 * d, l0 * d:l1 * d]
        corner = self.tile_rect((l0, t0)).topleft
        size = (round((l1 - l0) * self.tile_w), round((t1 - t0) * self.tile_h))
        self.cone_view = (block, corner, size)
        if night:
            return                                      # at night the drone's light shows the cone instead
        picture = pygame.Surface((block.shape[1], block.shape[0]), pygame.SRCALPHA)
        picture.fill((*FOV_COLOR[:3], 0))
        alpha = pygame.surfarray.pixels_alpha(picture)
        alpha[:] = np.round(block.T * FOV_COLOR[3]).astype(np.uint8)
        del alpha                                       # unlock the surface
        self.screen.blit(pygame.transform.smoothscale(picture, size), corner)

    def _draw_route(self, sim):
        """The drone's planned A* route, Google Maps style: blue with a light edge, ending in a pin."""
        route = sim.drone.route
        if route is None or not route.path:
            return
        points = [self.tile_center(sim.drone_draw_pos())]
        points += [self.tile_center(cell) for cell in route.path[1:]]

        # Round off only the ends and the turns; straight runs need no joints.
        turns = [points[0], points[-1]]
        for a, b, c in zip(points, points[1:], points[2:]):
            if (b[0] - a[0]) * (c[1] - b[1]) != (b[1] - a[1]) * (c[0] - b[0]):
                turns.append(b)
        casing = self.route_w + 2 * self.line_w
        for color, width in ((ROUTE_CASING, casing), (ROUTE_COLOR, self.route_w)):
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, width)
            for point in turns:
                pygame.draw.circle(self.screen, color, point, (width - 1) / 2)
        self._draw_pin(self.tile_center(route.goal))

    def _draw_traveled_path(self, traveled_path):
        """Draw the complete frozen mission route with the viewmode-six route style."""
        if len(traveled_path) < 2:
            return
        points = [self.tile_center(cell) for cell in traveled_path]
        turns = [points[0], points[-1]]
        for a, b, c in zip(points, points[1:], points[2:]):
            if (b[0] - a[0]) * (c[1] - b[1]) != (b[1] - a[1]) * (c[0] - b[0]):
                turns.append(b)
        casing = self.route_w + 2 * self.line_w
        for color, width in ((ROUTE_CASING, casing), (ROUTE_COLOR, self.route_w)):
            pygame.draw.lines(self.screen, color, False, points, width)
            for point in turns:
                pygame.draw.circle(self.screen, color, point, (width - 1) / 2)

    def _draw_pin(self, point: tuple):
        """Red map pin whose tip sits on point."""
        x, y = point
        r = max(4.0, self.tile_w * 0.45)
        head = (x, y - 2.2 * r)
        shadow = pygame.Rect(0, 0, round(r * 1.4), round(r * 0.6))
        shadow.center = (round(x), round(y))
        pygame.draw.ellipse(self.screen, (0, 0, 0), shadow)
        pygame.draw.polygon(self.screen, GOOGLE_RED, [(x - r * 0.8, head[1] + r * 0.55),
                                                      (x + r * 0.8, head[1] + r * 0.55), (x, y)])
        aa_circle(self.screen, GOOGLE_RED, head, r)
        aa_circle(self.screen, PIN_DOT, head, r * 0.38)

    def _draw_objects(self, mission):
        """
        Draw objects by what the drone knows about them:
          not seen yet  -> faint "?" (only with "Show hidden" on)
          seen, unclear -> solid "?"
          identified    -> its own picture
        Each stands on a small shadow so it reads on any ground.
        """
        for pos, obj_type in mission.objects.items():
            known = mission.known.get(pos)
            if known is None:
                if not self.show_hidden_objects:
                    continue
                image = self.question_tp
            elif known == "UNKNOWN":
                image = self.question_op
            else:
                image = self.obj_images[obj_type]

            cx, cy = self.tile_center(pos)
            self.screen.blit(self.icon_shadow, (cx - self.icon_shadow.get_width() / 2,
                                                cy - self.icon_shadow.get_height() / 2 + self.tile_h * 0.3))
            # Standing on the tile: the bottom of the picture sits near the tile's bottom edge.
            self.screen.blit(image, (cx - image.get_width() / 2,
                                     cy + self.tile_h * 0.4 - image.get_height()))

    @staticmethod
    def drone_scale(altitude: float, height_above_ground: float) -> float:
        """
        How big to draw the drone: bigger the higher it is (like something closer to a viewer
        looking down from above), and smaller still as it comes down near the ground.
        """
        high = min(max(altitude / DRONE_SCALE_ALTITUDE, 0.0), 1.0)
        size = DRONE_SCALE_LOW + (DRONE_SCALE_HIGH - DRONE_SCALE_LOW) * high
        near = min(max(height_above_ground / config.CRUISE_HEIGHT, 0.0), 1.0)
        return size * (DRONE_SCALE_NEAR_GROUND + (1 - DRONE_SCALE_NEAR_GROUND) * near)

    def _draw_drone(self, sim):
        """
        Draw the drone turned to face its heading, with a heading marker. It's drawn bigger the
        higher it flies, and its shadow falls farther away the higher it is above the ground.
        Under the trees, the crowns are drawn over it (leafy, partly see-through), it has no
        shadow, and a faint ring shows where it is.
        """
        drone = sim.drone
        center = self.tile_center(sim.drone_draw_pos())
        scale = self.drone_scale(drone.altitude, drone.height_above_ground)
        image, shadow = self._rotated_drone(drone.angle, scale)
        cover = sim.canopy_cover() if hasattr(sim, "canopy_cover") else 0.0
        box = image.get_rect(center=(round(center[0]), round(center[1])))
        foliage = self._grab_foliage(box) if cover > 0.02 else None

        if cover < 0.98:
            height = drone.height_above_ground / config.CRUISE_HEIGHT
            reach = max(0.15, min(height, 3.0)) * self.tile_w / satellite.REFERENCE_TILE_PX
            shadow.set_alpha(round(255 * (1 - cover)))
            self.screen.blit(shadow, (center[0] - shadow.get_width() / 2 + SHADOW_OFFSET[0] * reach,
                                      center[1] - shadow.get_height() / 2 + SHADOW_OFFSET[1] * reach))
        if cover > 0.02:
            image = self._shaded_drone(image, cover)
        self.screen.blit(image, box)
        marker = self.drone_radius * scale
        if foliage is not None:
            self._draw_foliage(foliage, box, cover)
            marker = self._draw_locator(center, marker, cover)
        self._draw_heading_marker(center, drone.angle, marker)

    def _rotated_drone(self, angle: float, scale: float = 1.0) -> tuple:
        """
        The drone image turned to face angle (degrees, counterclockwise from east) at scale,
        and a dark see-through copy of it for its shadow. Rotations are rounded to
        ROTATION_STEP and sizes to DRONE_SIZE_STEP, and cached, so each is only made once.
        """
        key = (int(round(angle / ROTATION_STEP)) * ROTATION_STEP % 360, round(scale / DRONE_SIZE_STEP))
        if key not in self.rotated_drones:
            if len(self.rotated_drones) > 600:
                self.rotated_drones.clear()
            image = pygame.transform.rotozoom(self.drone, key[0] - DRONE_IMAGE_FACING, key[1] * DRONE_SIZE_STEP)
            shadow = image.copy()
            shadow.fill((0, 0, 0), special_flags=pygame.BLEND_RGB_MULT)
            shadow.fill((255, 255, 255, SHADOW_ALPHA), special_flags=pygame.BLEND_RGBA_MULT)
            self.rotated_drones[key] = (image, shadow)
        return self.rotated_drones[key]

    @staticmethod
    def _shaded_drone(image: pygame.Surface, cover: float) -> pygame.Surface:
        """The drone in the green shade under the trees."""
        shaded = image.copy()
        k = 1 - 0.45 * cover
        shaded.fill((round(255 * k * 0.8), round(255 * k), round(255 * k * 0.85)), special_flags=pygame.BLEND_RGB_MULT)
        return shaded

    def _grab_foliage(self, box: pygame.Rect):
        """The map (with its tree crowns) where the drone is about to be drawn, to lay back over it."""
        area = box.clip(self.screen.get_rect()).clip(self.view_rect)
        if area.width < 2 or area.height < 2:
            return None
        return area, self.screen.subsurface(area).copy().convert_alpha()

    def _leaf_noise(self) -> np.ndarray:
        """A tiling pattern of leafy clumps and gaps, 0-1, indexed [x, y]."""
        if getattr(self, "_leaves", None) is None:
            rng = np.random.default_rng(7)
            n = rng.random((LEAF_NOISE_SIZE, LEAF_NOISE_SIZE))
            for radius in (3, 2, 1):                     # blur (wrapping, so it tiles) into soft clumps
                n = sum(np.roll(np.roll(n, dx, 0), dy, 1)
                        for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1))
                n = (n - n.min()) / (n.max() - n.min())
            self._leaves = np.clip((n - 0.3) * 2.0, 0.0, 1.0)
        return self._leaves

    def _draw_foliage(self, foliage, box: pygame.Rect, cover: float):
        """Lay the crowns back over the drone: thick where the leaves are, thin in the gaps."""
        area, patch = foliage
        leaves = self._leaf_noise()
        k = LEAF_NOISE_PER_TILE / max(self.tile_w, 1e-6)
        xs = ((np.arange(area.left, area.right) - self.map_rect.left) * k).astype(int) % LEAF_NOISE_SIZE
        ys = ((np.arange(area.top, area.bottom) - self.map_rect.top) * k).astype(int) % LEAF_NOISE_SIZE
        low, high = LEAF_ALPHA
        alpha = pygame.surfarray.pixels_alpha(patch)
        alpha[...] = (cover * (low + (high - low) * leaves[np.ix_(xs, ys)])).astype(np.uint8)
        del alpha                                        # unlock the surface before drawing it
        self.screen.blit(patch, area)

    def _draw_locator(self, center: tuple, radius: float, cover: float) -> float:
        """A faint ring around the hidden drone, so the operator can still find it under the trees. Returns its radius."""
        r = round(radius + max(3, self.tile_w * 0.2))
        ring = pygame.Surface((2 * r + 4, 2 * r + 4), pygame.SRCALPHA)
        pygame.draw.circle(ring, (255, 255, 255, round(150 * cover)), (r + 2, r + 2), r, max(1, self.line_w))
        self.screen.blit(ring, (center[0] - r - 2, center[1] - r - 2))
        return r

    def _draw_heading_marker(self, center: tuple, angle: float, radius: float = None):
        """
        Small triangle just outside the drone, pointing the way it faces.
        The drone image looks almost the same from every side, so the marker
        makes the direction clear.
        """
        a = math.radians(angle)
        dx, dy = math.cos(a), -math.sin(a)          # screen y grows downward
        r = (self.drone_radius if radius is None else radius) + 2
        size = max(3.0, self.tile_w * 0.25)
        tip = (center[0] + dx * (r + size), center[1] + dy * (r + size))
        base = (center[0] + dx * r, center[1] + dy * r)
        side = (-dy * size * 0.75, dx * size * 0.75)    # perpendicular to the direction
        points = [tip, (base[0] + side[0], base[1] + side[1]), (base[0] - side[0], base[1] - side[1])]
        pygame.draw.polygon(self.screen, GOOGLE_BLUE, points)
        pygame.draw.polygon(self.screen, WHITE, points, self.line_w)
