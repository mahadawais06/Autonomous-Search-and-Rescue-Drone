"""
Operator panel on the left of the window, in the style of the Google Maps
side panel: white, plain type, round action buttons, and switches.

Drawn entirely in code (no images). Sizes are in points and multiplied by
`scale` (the screen's DPI scale), so the panel stays sharp and the same
physical size on high-DPI screens. Static parts are painted once onto the
cached backdrop; only the parts that change are drawn each frame.
"""

import math

import pygame
import pygame.gfxdraw
from mission import PERSON_LABELS
from target_identifier import weather_label, weather_reach_text

import config
from config import LOW_BATTERY

# Google Maps colors
SURFACE = (255, 255, 255)
TEXT = (32, 33, 36)
SECONDARY = (95, 99, 104)
DIVIDER = (218, 220, 224)
HOVER = (241, 243, 244)
BLUE = (26, 115, 232)
BLUE_HOVER = (23, 94, 196)
BLUE_TONAL = (232, 240, 254)
BLUE_TONAL_HOVER = (210, 227, 252)
TRACK_ON = (138, 180, 248)
TRACK_OFF = (189, 193, 198)
BATTERY_OUTLINE = (154, 160, 166)   # battery outline; only the fill changes color
GREEN = (30, 142, 62)          # battery: plenty of charge
AMBER = (249, 171, 0)          # battery: low
RED = (217, 48, 37)            # battery: nearly empty
WINDOW_BG = (38, 40, 43)       # around the map when it doesn't fill the window
SHADOW_PX = 8                  # soft shadow the panel casts over the map
MIN_HEIGHT = 728               # points: the panel's controls need this much height

# Landscape choices on the setup screen (shown where the map layers go once the mission starts).
COVER_OPTIONS = [("FOREST", "Forest"), ("MIXED", "Mixed"), ("PLAINS", "Plains")]
WEATHER_OPTIONS = [("CLEAR", "Clear"), ("RAIN", "Rain"), ("FOG", "Fog"), ("NIGHT", "Night")]
LANDSCAPE_SWITCHES = [("fields", "Dirt and Mud"), ("trails", "Hiking trails")]

LAYERS = [                     # (view name, key, label), in key order
    ("elevation", "1", "Elevation colors"),
    ("contours", "2", "Contour lines"),
    ("targets", "3", "Target backlog"),
    ("searched", "4", "Searched area"),
    ("probability", "5", "Probability"),
    ("route", "6", "Planned route"),
]
MINUTE_STEP = 5           # the minutes box moves in 5-minute steps
MAX_ELAPSED_HOURS = 72    # longest time since last seen the setup screen allows
MAP_SIZE_MIN, MAP_SIZE_MAX, MAP_SIZE_STEP = 20, 100, 5   # map width / height on the setup screen, in tiles
SETUP_HINT = "Click the map where the person was last seen."
MENU_SHADOW = (210, 212, 216)

# Weather picker in the style of Apple's segmented control: a light grey track with a white
# thumb that slides to the chosen option.
APPLE_TRACK = (238, 238, 240)
APPLE_TRACK_HOVER = (226, 226, 230)
APPLE_SEPARATOR = (200, 200, 205)
APPLE_THUMB_BORDER = (0, 0, 0, 14)
APPLE_SLIDE = 16.0                   # how quickly the thumb slides over (higher is faster)
WEATHER_ICON_COLORS = {              # icon color on the chosen option; the others are grey
    "CLEAR": (255, 170, 0),          # sun
    "RAIN": (10, 132, 255),          # rain cloud
    "FOG": (110, 110, 118),          # fog cloud
    "NIGHT": (94, 92, 230),          # moon
}

SHORTCUTS = [
    ("Left click", "Use map tool"),
    ("Right drag", "Tool on a box"),
    ("B V E F", "Pick map tool"),
    ("Tab", "Dashboard"),
    ("Space", "New map"),
    ("X", "Abort Mission")
]


def mix(a: tuple, b: tuple, t: float) -> tuple:
    """Blend color a toward color b (t = 0: a, t = 1: b)."""
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def luminance(color: tuple) -> float:
    """Perceived brightness of a color, 0 (black) to 1 (white)."""
    r, g, b = (c / 255 for c in color[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def battery_color(percent: float) -> tuple:
    """Green when well charged, fading to amber at LOW_BATTERY and to red near empty."""
    low, empty = LOW_BATTERY, LOW_BATTERY * 0.4
    if percent >= 2 * low:
        return GREEN
    if percent >= low:
        return mix(AMBER, GREEN, (percent - low) / low)
    if percent >= empty:
        return mix(RED, AMBER, (percent - empty) / (low - empty))
    return RED


def format_hours(hours: float) -> str:
    """Hours as a clock, H:MM:SS, e.g. 2:30:43 for two and a half hours and 43 seconds."""
    total = max(0, int(hours * 3600))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}"


def make_font(size: int, medium: bool = False) -> pygame.font.Font:
    """Roboto if installed (Google's typeface), else Segoe UI, else Arial."""
    names = ["robotomedium", "segoeuisemibold"] if medium else ["roboto", "segoeui"]
    for name in names:
        if pygame.font.match_font(name):
            return pygame.font.SysFont(name, size)
    return pygame.font.SysFont("arial", size, bold=medium)


def aa_circle(surface, color, center, radius):
    """Filled circle with smooth (anti-aliased) edges."""
    x, y, r = round(center[0]), round(center[1]), round(radius)
    pygame.gfxdraw.aacircle(surface, x, y, r, color)
    pygame.gfxdraw.filled_circle(surface, x, y, r, color)


class Sidebar:
    def __init__(self, width: int, height: int, scale: float = 1.0):
        self.rect = pygame.Rect(0, 0, width, height)
        self.s = s = scale
        px = lambda points: round(points * s)
        self.px = px

        self.title_font = make_font(px(22))
        self.subtitle_font = make_font(px(14))
        self.headline_font = make_font(px(18), medium=True)
        self.body_font = make_font(px(14))
        self.section_font = make_font(px(14), medium=True)
        self.label_font = make_font(px(12), medium=True)
        self.small_font = make_font(px(12))
        self._text_cache = {}

        pad = px(24)
        self.pad = pad
        inner = width - 2 * pad

        self.headline_y = px(80)
        self.headline_line_h = px(21)             # the headline gets two lines, so long ones wrap
        # person, position, searched, speed, altitude, time, weather, battery
        self.detail_rows = [px(128) + i * px(26) for i in range(8)]
        self.divider_ys = [px(70), px(350)]

        # Round action buttons in a row, labels underneath (like Directions / Save / Share).
        top, column = px(362), inner // 3
        self.button_radius = px(20)
        self.pause_rect, self.reset_rect, self.debug_rect = (
            pygame.Rect(pad + i * column, top, column, px(68)) for i in range(3))
        self.divider_ys.append(px(446))

        self.layers_title_y = px(460)
        row_h = px(28)
        self.layer_rects = {name: pygame.Rect(0, px(486) + i * row_h, width, row_h)
                            for i, (name, _, _) in enumerate(LAYERS)}
        layers_bottom = px(486) + len(LAYERS) * row_h
        self.divider_ys.append(layers_bottom + px(10))

        self.line_h = line_h = px(18)
        self.shortcuts_top = height - pad - (len(SHORTCUTS)) * line_h
        self.show_shortcuts = self.shortcuts_top > layers_bottom + px(12)
        self.fps_pos = (width - pad, height - pad)

        # Pre-mission setup controls, only shown on the "Set the last known position" screen:
        # a person type menu, and hours / minutes boxes for the time since the person was last seen.
        self.setup_person_types = ["CLIMBER", "HIKER", "SWIMMER", "TOURIST"]
        self.selected_person_type = "TOURIST"
        self.person_dropdown_open = False
        self.highlighted_person = None            # option under the arrow keys while the menu is open
        self.elapsed_minutes = 60
        self.editing_field = None                 # the box being typed into ("hours", "minutes", "width", "height")
        self.edit_text = None                     # digits typed so far (None: nothing yet, value selected)
        self._mouse = (-1, -1)

        self.map_size = (config.MAP_WIDTH, config.MAP_HEIGHT)   # tiles, chosen before the mission

        # Landscape: how much forest, and whether there are mud fields and hiking trails.
        # Drawn over the map layers section on the setup screen (the layers do nothing before the mission).
        self.landscape = {"cover": "MIXED", "fields": True, "trails": True}
        self.cover_caption_y = px(486)
        segment_w = inner // len(COVER_OPTIONS)
        self.cover_rects = {key: pygame.Rect(pad + i * segment_w, px(504), segment_w, px(32))
                            for i, (key, _) in enumerate(COVER_OPTIONS)}
        self.cover_rect = pygame.Rect(pad, px(504), segment_w * len(COVER_OPTIONS), px(32))
        self.landscape_switch_rects = {key: pygame.Rect(0, px(544) + i * row_h, width, row_h)
                                       for i, (key, _) in enumerate(LANDSCAPE_SWITCHES)}
        # Weather: four buttons under the switches. It doesn't make a new map, and W changes it any time.
        self.weather = "CLEAR"
        self.weather_caption_y = px(602)
        segment_w4 = inner // len(WEATHER_OPTIONS)
        self.weather_rects = {key: pygame.Rect(pad + i * segment_w4, px(620), segment_w4, px(32))
                              for i, (key, _) in enumerate(WEATHER_OPTIONS)}
        self.weather_rect = pygame.Rect(pad, px(620), segment_w4 * len(WEATHER_OPTIONS), px(32))
        self._weather_thumb_x = None              # where the sliding thumb is drawn (it eases to the choice)
        self._weather_clock = None
        self._apple_parts = {}                    # track, thumb and icons, drawn once (smooth edges)
        self.landscape_area = pygame.Rect(0, self.layers_title_y - px(6), width,
                                          layers_bottom + px(6) - (self.layers_title_y - px(6)))

        # Stacked under the title and hint: person type, time since last seen, map size.
        self.setup_title = self._wrap("Set the last known position", self.headline_font, inner)
        self.setup_hint = self._wrap(SETUP_HINT, self.body_font, inner, max_lines=3)
        self.setup_hint_y = self.headline_y + len(self.setup_title) * self.headline_line_h + px(8)
        y = self.setup_hint_y + len(self.setup_hint) * px(20) + px(8)
        field_h, gap, caption_h = px(36), px(8), px(16)
        box_w = (inner - px(8)) // 2

        self.person_selector_rect = pygame.Rect(pad, y, inner, field_h)
        option_h = px(34)
        self.person_option_rects = {
            kind: pygame.Rect(pad, self.person_selector_rect.bottom + px(4) + i * option_h, inner, option_h)
            for i, kind in enumerate(self.setup_person_types)}
        self.person_menu_rect = pygame.Rect(pad, self.person_selector_rect.bottom + px(4),
                                            inner, option_h * len(self.setup_person_types))
        y = self.person_selector_rect.bottom + gap

        self.time_caption_y = y
        self.hours_rect = pygame.Rect(pad, y + caption_h, box_w, field_h)
        self.minutes_rect = pygame.Rect(pad + box_w + px(8), y + caption_h, box_w, field_h)
        self.time_input_rect = self.hours_rect.union(self.minutes_rect)
        y = self.hours_rect.bottom + gap

        self.size_caption_y = y
        self.width_rect = pygame.Rect(pad, y + caption_h, box_w, field_h)
        self.height_rect = pygame.Rect(pad + box_w + px(8), y + caption_h, box_w, field_h)
        self.size_input_rect = self.width_rect.union(self.height_rect)
        self.setup_bottom = self.width_rect.bottom

        self.setup_boxes = {"hours": self.hours_rect, "minutes": self.minutes_rect,
                            "width": self.width_rect, "height": self.height_rect}
        self.steppers = {}                        # (field, +1/-1) -> clickable arrow area
        arrow_h = (field_h - px(4)) // 2
        for field, rect in self.setup_boxes.items():
            arrows_x = rect.right - px(26)
            self.steppers[(field, +1)] = pygame.Rect(arrows_x, rect.top + px(2), px(24), arrow_h)
            self.steppers[(field, -1)] = pygame.Rect(arrows_x, rect.top + px(2) + arrow_h, px(24), arrow_h)

    # --- Setup screen input ---

    @property
    def elapsed_hours_part(self) -> int:
        return self.elapsed_minutes // 60

    @property
    def elapsed_minutes_part(self) -> int:
        return self.elapsed_minutes % 60

    def step(self, field: str, direction: int):
        """One step up (+1) or down (-1) in any of the setup boxes."""
        if field in ("width", "height"):
            w, h = self.map_size
            value = (w if field == "width" else h) + direction * MAP_SIZE_STEP
            value = max(MAP_SIZE_MIN, min(MAP_SIZE_MAX, value))
            self.map_size = (value, h) if field == "width" else (w, value)
        else:
            self.step_elapsed(field, direction)

    def at_limit(self, field: str, direction: int) -> bool:
        """True if the box can't go any further that way (its arrow is greyed out)."""
        if field in ("width", "height"):
            value = self.map_size[0 if field == "width" else 1]
            return value <= MAP_SIZE_MIN if direction < 0 else value >= MAP_SIZE_MAX
        return self.elapsed_minutes <= 0 if direction < 0 else self.elapsed_minutes >= MAX_ELAPSED_HOURS * 60

    def step_elapsed(self, field: str, direction: int):
        """One step up or down: an hour in the hours box, MINUTE_STEP minutes in the minutes box."""
        step = 60 if field == "hours" else MINUTE_STEP
        if field == "minutes" and direction > 0:     # snap to the next step, e.g. 1:07 -> 1:10
            total = (self.elapsed_minutes // MINUTE_STEP + 1) * MINUTE_STEP
        elif field == "minutes":                   # back to the previous step, e.g. 1:07 -> 1:05
            total = (-(-self.elapsed_minutes // MINUTE_STEP) - 1) * MINUTE_STEP
        else:
            total = self.elapsed_minutes + direction * step
        self.elapsed_minutes = max(0, min(MAX_ELAPSED_HOURS * 60, total))

    def handle_setup_click(self, pos: tuple) -> bool:
        """A click on the setup screen. Returns True if a setup control used it."""
        self.commit_typing()                       # clicking anywhere finishes typing into a box
        if self.person_dropdown_open:
            self.person_dropdown_open = False      # any click closes the menu...
            for kind, rect in self.person_option_rects.items():
                if rect.collidepoint(pos):         # ...and a click on an option picks it
                    self.selected_person_type = kind
            return True                            # so a stray click doesn't start the mission
        for key, rect in self.cover_rects.items():
            if rect.collidepoint(pos):
                self.landscape["cover"] = key
                return True
        for key, rect in self.weather_rects.items():
            if rect.collidepoint(pos):
                self.weather = key
                return True
        for key, rect in self.landscape_switch_rects.items():
            if rect.collidepoint(pos):
                self.landscape[key] = not self.landscape[key]
                return True
        if self.person_selector_rect.collidepoint(pos):
            self.person_dropdown_open = True
            self.highlighted_person = self.selected_person_type
            return True
        for (field, direction), rect in self.steppers.items():
            if rect.collidepoint(pos):
                self.step(field, direction)
                return True
        for field, rect in self.setup_boxes.items():
            if rect.collidepoint(pos):                 # click on the number: type a new one
                self.editing_field, self.edit_text = field, None
                return True
        return False

    def commit_typing(self):
        """Use what was typed (kept within limits) and stop typing."""
        field, text = self.editing_field, self.edit_text
        self.editing_field, self.edit_text = None, None
        if not field or not text:
            return
        value = int(text)
        if field in ("width", "height"):
            value = max(MAP_SIZE_MIN, min(MAP_SIZE_MAX, value))
            w, h = self.map_size
            self.map_size = (value, h) if field == "width" else (w, value)
            return
        hours, minutes = divmod(self.elapsed_minutes, 60)
        if field == "hours":
            hours = value
        else:
            minutes = min(59, value)
        self.elapsed_minutes = max(0, min(MAX_ELAPSED_HOURS * 60, hours * 60 + minutes))

    def handle_setup_wheel(self, pos: tuple, direction: int) -> bool:
        """Mouse wheel over a setup box changes it; over the open menu, moves the highlight."""
        self.commit_typing()
        if self.person_dropdown_open and self.person_menu_rect.collidepoint(pos):
            self._move_highlight(-direction)
            return True
        for field, rect in self.setup_boxes.items():
            if rect.collidepoint(pos):
                self.step(field, 1 if direction > 0 else -1)
                return True
        return False

    def handle_setup_key(self, event) -> bool:
        """
        Typing into a setup box (digits, Backspace, Tab, Enter, Esc, arrows), or working
        the open person type menu (arrows, Enter, Esc). Returns True if used.
        """
        if self.editing_field is not None:
            return self._typing_key(event)
        if not self.person_dropdown_open:
            return False
        if event.key in (pygame.K_UP, pygame.K_DOWN):
            self._move_highlight(-1 if event.key == pygame.K_UP else 1)
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            self.selected_person_type = self.highlighted_person or self.selected_person_type
            self.person_dropdown_open = False
        elif event.key == pygame.K_ESCAPE:
            self.person_dropdown_open = False
        else:
            return False
        return True

    def _typing_key(self, event) -> bool:
        field = self.editing_field
        digits = 3 if field in ("width", "height") else 2
        if event.unicode and event.unicode.isdigit():
            text = (self.edit_text or "") + event.unicode
            self.edit_text = text[-digits:]            # keeps the last few digits typed
        elif event.key == pygame.K_BACKSPACE:
            self.edit_text = (self.edit_text or "")[:-1]
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.commit_typing()
        elif event.key == pygame.K_TAB:                # on to the next box
            self.commit_typing()
            order = list(self.setup_boxes)
            self.editing_field = order[(order.index(field) + 1) % len(order)]
        elif event.key == pygame.K_ESCAPE:             # back to how it was
            self.editing_field, self.edit_text = None, None
        elif event.key in (pygame.K_UP, pygame.K_DOWN):
            self.commit_typing()
            self.step(field, 1 if event.key == pygame.K_UP else -1)
            self.editing_field = field
        else:
            return False
        return True

    def _move_highlight(self, step: int):
        kinds = self.setup_person_types
        current = kinds.index(self.highlighted_person or self.selected_person_type)
        self.highlighted_person = kinds[max(0, min(len(kinds) - 1, current + step))]

    # --- Clicks ---

    def view_at(self, pos: tuple):
        """Name of the map layer row under pos, or None."""
        for name, rect in self.layer_rects.items():
            if rect.collidepoint(pos):
                return name
        return None

    # --- Drawing helpers ---

    def text(self, text: str, font: pygame.font.Font, color: tuple) -> pygame.Surface:
        """Rendered text, cached because the same strings are drawn every frame."""
        key = (text, id(font), color)
        if key not in self._text_cache:
            if len(self._text_cache) > 500:
                self._text_cache.clear()
            self._text_cache[key] = font.render(text, True, color)
        return self._text_cache[key]

    def _wrap(self, text: str, font: pygame.font.Font, width: int, max_lines: int = 2) -> list:
        """Break text into lines that fit in width pixels, at most max_lines (the last one shortened)."""
        lines, line = [], ""
        for word in text.split():
            candidate = f"{line} {word}" if line else word
            if line and font.size(candidate)[0] > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        if len(lines) > max_lines:
            lines = lines[:max_lines - 1] + [" ".join(lines[max_lines - 1:])]
        return [self._fit(l, font, width) for l in lines]

    def _fit(self, text: str, font: pygame.font.Font, width: int) -> str:
        """Shorten text with an ellipsis so it fits in width pixels."""
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "…")[0] > width:
            text = text[:-1]
        return text + "…"

    # --- Static parts (painted once into the backdrop) ---

    def draw_shadow(self, surface: pygame.Surface):
        """Soft shadow the panel casts to its right (drawn after the map, so it falls on it)."""
        size = (self.px(SHADOW_PX), self.rect.height)
        shadow = getattr(self, "_shadow", None)
        if shadow is None or shadow.get_size() != size:      # made once, then reused
            shadow = self._shadow = pygame.Surface(size, pygame.SRCALPHA)
            for i in range(size[0]):
                alpha = round(70 * (1 - i / size[0]) ** 2)
                pygame.draw.line(shadow, (0, 0, 0, alpha), (i, 0), (i, size[1]))
        surface.blit(shadow, (self.rect.right, 0))

    def draw_static(self, surface: pygame.Surface):
        px, pad = self.px, self.pad
        surface.fill(WINDOW_BG)
        pygame.draw.rect(surface, SURFACE, self.rect)

        surface.blit(self.text("Bear Grylls Bot", self.title_font, TEXT), (pad, px(16)))
        surface.blit(self.text("Search and rescue drone", self.subtitle_font, SECONDARY), (pad, px(44)))
        for y in self.divider_ys:
            pygame.draw.line(surface, DIVIDER, (0, y), (self.rect.right - 1, y))

        surface.blit(self.text("Map layers", self.section_font, TEXT), (pad, self.layers_title_y))
        for name, key, label in LAYERS:
            rect = self.layer_rects[name]
            cap = pygame.Rect(pad, rect.centery - px(10), px(20), px(20))
            pygame.draw.rect(surface, DIVIDER, cap, 1, border_radius=px(4))
            key_text = self.text(key, self.label_font, SECONDARY)
            surface.blit(key_text, key_text.get_rect(center=cap.center))
            label_text = self.text(label, self.body_font, TEXT)
            surface.blit(label_text, label_text.get_rect(midleft=(cap.right + px(14), rect.centery)))

        if self.show_shortcuts:
            surface.blit(self.text("Keyboard shortcuts", self.label_font, SECONDARY),
                         (pad, self.shortcuts_top))
            for i, (keys, action) in enumerate(SHORTCUTS):
                y = self.shortcuts_top + (i + 1) * self.line_h
                surface.blit(self.text(keys, self.small_font, TEXT), (pad, y))
                surface.blit(self.text(action, self.small_font, SECONDARY), (pad + px(88), y))

    # --- Changing parts (drawn every frame) ---

    def draw(self, surface: pygame.Surface, status, fps: float, paused: bool,
             show_hidden: bool, views: dict, mouse_pos: tuple, waiting_for_lkp: bool,person: str = None, elapsed_hours=None,
             mission_summary: dict = None, setup_person_type: str = None, elapsed_minutes: int = None,
             setup_map_size: tuple = None, setup_landscape: dict = None, setup_weather: str = None,
             weather: str = None, ready_to_start: bool = False):
        self._mouse = mouse_pos
        if setup_map_size is not None:
            self.map_size = tuple(setup_map_size)
        if setup_landscape is not None:
            self.landscape = dict(setup_landscape)
        if setup_weather is not None:
            self.weather = setup_weather
        if setup_person_type is not None:
            self.selected_person_type = setup_person_type
        if elapsed_minutes is not None:
            self.elapsed_minutes = elapsed_minutes


        pause_label = "Pause" if not paused else ("Play" if ready_to_start else "Resume")
        self._action(surface, self.pause_rect, pause_label,
                     "play" if paused else "pause", mouse_pos, primary=True)
        # if mission_summary is None:
        self._action(surface, self.reset_rect, "Reset", "reset", mouse_pos)
        self._action(surface, self.debug_rect, "Hide Unknown" if show_hidden else "Show Unknown",
                     "eye" if show_hidden else "eye_off", mouse_pos)


        if mission_summary is not None:
            self._draw_mission_summary(surface, mission_summary)
        else:
            self._draw_status(surface, status, waiting_for_lkp, person, elapsed_hours, weather, ready_to_start)

        if waiting_for_lkp and mission_summary is None:
            self._draw_landscape(surface)
        else:
            for name, rect in self.layer_rects.items():
                if rect.collidepoint(mouse_pos):
                    hover = pygame.Surface(rect.size, pygame.SRCALPHA)
                    hover.fill((*SECONDARY, 22))
                    surface.blit(hover, rect)
                self._switch(surface, (rect.right - self.pad - self.px(17), rect.centery), views.get(name, False))

        fps_text = self.text(f"{fps:.0f} FPS", self.small_font, SECONDARY)
        surface.blit(fps_text, fps_text.get_rect(bottomright=self.fps_pos))

    def _draw_mission_summary(self, surface, summary: dict):
        """Replace the live status area with a frozen mission summary."""
        px, pad = self.px, self.pad
        inner = self.rect.width - 2 * pad
        surface.blit(self.text("Mission Summary", self.headline_font, TEXT),
                     (pad, self.headline_y))

        elapsed = summary["time_elapsed"]
        total_seconds = max(0, round(elapsed))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        elapsed_text = f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"
        stats = [
            ("Person Type", summary.get("person_type", "Unknown")),
            ("Weather", summary.get("weather", "Clear")),
            ("Found At", str(summary["found_at"]) if summary.get("found_at") else "Not found"),
            ("Battery Consumed", f"{summary['battery_consumed']:.1f}%"),
            ("Time Elapsed", elapsed_text),
            ("Tiles Checked", str(summary["tiles_checked"])),
            ("Tiles Scanned", f"{summary['percent_tiles_scanned']:.1f}%"),
        ]
        for i, (label, value) in enumerate(stats):
            y = self.detail_rows[i] + px(4)
            surface.blit(self.text(label, self.small_font, SECONDARY),
                         (pad, y))
            surface.blit(self.text(value, self.body_font, TEXT),
                         (pad + px(120), y - px(1)))

        success = summary["result"] == "MISSION SUCCESS"
        card = pygame.Rect(pad, self.detail_rows[len(stats)] + px(8), inner, px(26))   # under the last row
        pygame.draw.rect(surface, (232, 245, 233) if success else (252, 232, 230),
                         card, border_radius=px(6))
        result_font = make_font(px(14), medium=True)
        result_color = GREEN if success else RED
        result_text = self.text(summary["result"], result_font, result_color)
        surface.blit(result_text, result_text.get_rect(center=card.center))

    def _draw_status(self, surface, status, waiting_for_lkp, person=None, elapsed_hours=None, weather=None,
                     ready_to_start=False):
        px, pad = self.px, self.pad
        inner = self.rect.width - 2 * pad
        if waiting_for_lkp:
            # Wrapped to the panel's width, so nothing runs onto the map.
            for i, line in enumerate(self.setup_title):
                surface.blit(self.text(line, self.headline_font, BLUE),
                             (pad, self.headline_y + i * self.headline_line_h))
            for i, line in enumerate(self.setup_hint):
                surface.blit(self.text(line, self.body_font, SECONDARY), (pad, self.setup_hint_y + i * px(20)))
            self._draw_setup(surface)
            return

        headline, *details = status
        if ready_to_start:
            headline = "Click play to start the mission"
        for i, line in enumerate(self._wrap(headline, self.headline_font, inner)):
            surface.blit(self.text(line, self.headline_font, BLUE if ready_to_start else TEXT),
                         (pad, self.headline_y + i * self.headline_line_h))
        values = [detail.split(": ", 1)[-1] for detail in details]   # position, searched, speed, altitude, battery
        rows = [("person", "Target", person or "Unknown")]
        rows += zip(("pin", "search", "speed", "altitude"),
                    ("Position", "Searched", "Speed", "Altitude"), values)
        if elapsed_hours is not None:
            rows.append(("clock", "Time elapsed", format_hours(elapsed_hours)))
        if weather is not None:
            # The weather, with how far and how well the camera sees in it on the right.
            rows.append((("weather", weather), weather_reach_text(weather), weather_label(weather)))
        for y, (icon, label, value) in zip(self.detail_rows, rows):
            center_y = y + px(12)
            if isinstance(icon, tuple):           # a weather symbol, as on the setup screen
                symbol = self._apple_part(icon[1], (px(20), px(20)), SECONDARY)
                surface.blit(symbol, symbol.get_rect(center=(pad + px(10), center_y)))
            else:
                self._icon(surface, icon, (pad + px(10), center_y), SECONDARY)
            # The value gets the room the label leaves, so the two never run into each other
            # (fonts differ between computers). A value too long for that is shortened with "…".
            label_text = self.text(label, self.small_font, SECONDARY)
            room = inner - px(36) - label_text.get_width() - px(8)
            value_text = self.text(self._fit(value, self.body_font, room), self.body_font, TEXT)
            surface.blit(value_text, value_text.get_rect(midleft=(pad + px(36), center_y)))
            surface.blit(label_text, label_text.get_rect(midright=(self.rect.width - pad, center_y)))

        # Progress bar under "Searched", like Google's linear progress indicator.
        try:
            fraction = float(values[1].rstrip("%")) / 100
        except ValueError:
            fraction = 0.0
        bar = pygame.Rect(pad + px(36), self.detail_rows[2] + px(25), inner - px(36), px(4))
        pygame.draw.rect(surface, BLUE_TONAL_HOVER, bar, border_radius=px(2))
        done = bar.copy()
        done.width = max(0, round(bar.width * min(fraction, 1.0)))
        if done.width:
            pygame.draw.rect(surface, BLUE, done, border_radius=px(2))

        if len(values) > 4:
            self._draw_battery(surface, values[4], self.detail_rows[len(rows)])

    def _draw_battery(self, surface, value, y):
        """
        Small battery whose fill shrinks with the charge and fades from green through
        amber to red; the outline stays grey. The charge and time remaining sit beside
        it, e.g. "93%" over "3 min remaining", with a "Battery" label on the right.
        """
        px, pad = self.px, self.pad
        percent_text, _, note = value.partition("%")
        try:
            percent = max(0.0, min(100.0, float(percent_text)))
        except ValueError:
            percent = 100.0
        note = note.lstrip(" ·")

        center_y = y + px(16)
        body = pygame.Rect(0, 0, px(44), px(22))
        body.midleft = (pad, center_y)
        tip = pygame.Rect(body.right + px(1), center_y - px(4), px(3), px(8))
        pygame.draw.rect(surface, BATTERY_OUTLINE, body, width=max(1, px(2)), border_radius=px(6))
        pygame.draw.rect(surface, BATTERY_OUTLINE, tip, border_radius=px(1))
        fill = body.inflate(-px(8), -px(8))
        fill.width = round(fill.width * percent / 100)
        if fill.width:
            pygame.draw.rect(surface, battery_color(percent), fill, border_radius=px(3))

        left = body.right + px(16)
        head = self.text(f"{percent_text}%", self.section_font, TEXT)
        head_rect = head.get_rect(bottomleft=(left, center_y + px(2)))
        surface.blit(head, head_rect)
        label = self.text("Battery", self.small_font, SECONDARY)
        surface.blit(label, label.get_rect(midright=(self.rect.width - pad, head_rect.centery)))
        if note:
            room = self.rect.width - pad - left
            detail = self.text(self._fit(note, self.small_font, room), self.small_font, SECONDARY)
            surface.blit(detail, detail.get_rect(topleft=(left, center_y + px(3))))


    def _draw_setup(self, surface):
        """Person type menu and the time-since-last-seen boxes, with hover and focus feedback."""
        px, pad, mouse = self.px, self.pad, self._mouse
        radius = px(6)

        # Person type field: looks pressable, highlights under the mouse, outlined in blue while open.
        field = self.person_selector_rect
        is_open = self.person_dropdown_open
        hover = field.collidepoint(mouse) and not is_open
        pygame.draw.rect(surface, HOVER if hover else SURFACE, field, border_radius=radius)
        pygame.draw.rect(surface, BLUE if is_open else (SECONDARY if hover else DIVIDER), field,
                         width=max(1, px(2) if is_open else px(1)), border_radius=radius)
        surface.blit(self.text("Person type", self.small_font, BLUE if is_open else SECONDARY),
                     (field.left + px(10), field.top + px(3)))
        surface.blit(self.text(PERSON_LABELS.get(self.selected_person_type, "Person"), self.body_font, TEXT),
                     (field.left + px(10), field.top + px(17)))
        self._chevron(surface, (field.right - px(16), field.centery), up=is_open,
                      color=BLUE if is_open else SECONDARY)

        # Time since last seen (hours, minutes) and map size (width, height): boxes with up / down arrows.
        surface.blit(self.text("Time elapsed since last seen", self.small_font, SECONDARY),
                     (pad, self.time_caption_y))
        surface.blit(self.text("Map size (tiles)", self.small_font, SECONDARY), (pad, self.size_caption_y))
        w, h = self.map_size
        values = {"hours": str(self.elapsed_hours_part), "minutes": f"{self.elapsed_minutes_part:02d}",
                  "width": str(w), "height": str(h)}
        labels = {"hours": "Hours", "minutes": "Minutes", "width": "Width", "height": "Height"}
        for name, rect in self.setup_boxes.items():
            typing = self.editing_field == name
            box_hover = rect.collidepoint(mouse) and not is_open and not typing
            pygame.draw.rect(surface, HOVER if box_hover else SURFACE, rect, border_radius=radius)
            pygame.draw.rect(surface, BLUE if typing else (SECONDARY if box_hover else DIVIDER), rect,
                             width=max(1, px(2) if typing else px(1)), border_radius=radius)
            surface.blit(self.text(labels[name], self.small_font, BLUE if typing else SECONDARY),
                         (rect.left + px(10), rect.top + px(3)))
            value_pos = (rect.left + px(10), rect.top + px(17))
            if typing and self.edit_text is None:      # just clicked: the value is selected, typing replaces it
                shown = self.text(values[name], self.body_font, TEXT)
                pygame.draw.rect(surface, BLUE_TONAL, shown.get_rect(topleft=value_pos).inflate(px(4), 0))
                surface.blit(shown, value_pos)
            elif typing:                               # typed digits with a blinking cursor after them
                shown = self.text(self.edit_text, self.body_font, TEXT)
                surface.blit(shown, value_pos)
                if int(pygame.time.get_ticks() / 500) % 2 == 0:
                    x = value_pos[0] + shown.get_width() + px(1)
                    pygame.draw.line(surface, BLUE, (x, value_pos[1]), (x, value_pos[1] + shown.get_height() - px(2)),
                                     max(1, px(1)))
            else:
                surface.blit(self.text(values[name], self.body_font, TEXT), value_pos)
            for direction in (+1, -1):
                arrow = self.steppers[(name, direction)]
                at_limit = self.at_limit(name, direction)
                arrow_hover = arrow.collidepoint(mouse) and not is_open and not at_limit
                if arrow_hover:
                    pygame.draw.rect(surface, BLUE_TONAL_HOVER, arrow, border_radius=px(4))
                color = DIVIDER if at_limit else (BLUE if arrow_hover else SECONDARY)
                self._chevron(surface, arrow.center, up=direction > 0, color=color, size=0.8)

        # The open menu sits on top of everything below it.
        if is_open:
            menu = self.person_menu_rect
            shadow = menu.move(0, px(2))
            pygame.draw.rect(surface, MENU_SHADOW, shadow, border_radius=radius)
            pygame.draw.rect(surface, SURFACE, menu, border_radius=radius)
            for kind, rect in self.person_option_rects.items():
                selected = kind == self.selected_person_type
                under = rect.collidepoint(mouse) or (kind == self.highlighted_person
                                                     and not menu.collidepoint(mouse))
                if selected:
                    pygame.draw.rect(surface, BLUE_TONAL_HOVER if under else BLUE_TONAL, rect, border_radius=radius)
                elif under:
                    pygame.draw.rect(surface, HOVER, rect, border_radius=radius)
                font = self.section_font if selected else self.body_font
                text = self.text(PERSON_LABELS.get(kind, "Person"), font, BLUE if selected else TEXT)
                surface.blit(text, text.get_rect(midleft=(rect.left + px(12), rect.centery)))
                if selected:
                    self._check(surface, (rect.right - px(18), rect.centery), BLUE)
            pygame.draw.rect(surface, DIVIDER, menu, width=max(1, px(1)), border_radius=radius)

    def _draw_landscape(self, surface):
        """Setup screen: land cover (Forest / Mixed / Plains), switches for mud fields and trails, and weather."""
        px, pad, mouse = self.px, self.pad, self._mouse
        pygame.draw.rect(surface, SURFACE, self.landscape_area)   # covers the map layers list
        surface.blit(self.text("Landscape", self.section_font, TEXT), (pad, self.layers_title_y))
        surface.blit(self.text("Land cover", self.small_font, SECONDARY), (pad, self.cover_caption_y))

        self._segments(surface, COVER_OPTIONS, self.cover_rects, self.cover_rect, self.landscape["cover"])
        chosen = dict(WEATHER_OPTIONS).get(self.weather, "Clear")
        surface.blit(self.text(f"Weather · {chosen}", self.small_font, SECONDARY), (pad, self.weather_caption_y))
        self._apple_segments(surface, WEATHER_OPTIONS, self.weather_rects, self.weather_rect, self.weather)

        for key, label in LANDSCAPE_SWITCHES:
            rect = self.landscape_switch_rects[key]
            if rect.collidepoint(mouse):
                hover = pygame.Surface(rect.size, pygame.SRCALPHA)
                hover.fill((*SECONDARY, 22))
                surface.blit(hover, rect)
            text = self.text(label, self.body_font, TEXT)
            surface.blit(text, text.get_rect(midleft=(pad, rect.centery)))
            self._switch(surface, (rect.right - pad - px(17), rect.centery), self.landscape[key])

    def _segments(self, surface, options, rects, box, chosen_key):
        """A row of segmented buttons: the chosen one is filled blue-tonal, like a Material chip row."""
        px, mouse = self.px, self._mouse
        radius = px(6)
        pygame.draw.rect(surface, SURFACE, box, border_radius=radius)
        for i, (key, label) in enumerate(options):
            rect = rects[key]
            chosen = chosen_key == key
            hover = rect.collidepoint(mouse)
            corners = {"border_top_left_radius": radius if i == 0 else 0,
                       "border_bottom_left_radius": radius if i == 0 else 0,
                       "border_top_right_radius": radius if i == len(options) - 1 else 0,
                       "border_bottom_right_radius": radius if i == len(options) - 1 else 0}
            if chosen or hover:
                fill = (BLUE_TONAL_HOVER if hover else BLUE_TONAL) if chosen else HOVER
                pygame.draw.rect(surface, fill, rect, **corners)
            font = self.section_font if chosen else self.body_font
            text = self.text(label, font, BLUE if chosen else TEXT)
            surface.blit(text, text.get_rect(center=rect.center))
            if i:
                pygame.draw.line(surface, DIVIDER, (rect.left, rect.top), (rect.left, rect.bottom - 1))
        pygame.draw.rect(surface, DIVIDER, box, width=max(1, px(1)), border_radius=radius)

    def _smooth(self, size: tuple, draw) -> pygame.Surface:
        """A small picture with smooth edges: drawn by draw(surface, k) at k times the size, then shrunk."""
        k = 4
        big = pygame.Surface((size[0] * k, size[1] * k), pygame.SRCALPHA)
        draw(big, k)
        return pygame.transform.smoothscale(big, size)

    def _apple_part(self, name: str, size: tuple, color=None) -> pygame.Surface:
        """The track, the thumb (with its soft shadow), or a weather icon, drawn once and kept."""
        key = (name, size, color)
        part = self._apple_parts.get(key)
        if part is not None:
            return part
        px = self.px
        if name == "track":
            def draw(big, k):
                pygame.draw.rect(big, APPLE_TRACK, big.get_rect(), border_radius=px(9) * k)
        elif name == "thumb":                     # size includes room for the shadow around it
            def draw(big, k):
                body = big.get_rect().inflate(-px(4) * k, -px(4) * k)
                for grow, alpha in ((px(3), 10), (px(2), 16), (px(1), 24)):    # soft shadow, a little below
                    shadow = body.inflate(grow * k, grow * k).move(0, px(1) * k)
                    pygame.draw.rect(big, (0, 0, 0, alpha), shadow, border_radius=(px(7) + grow) * k)
                pygame.draw.rect(big, APPLE_THUMB_BORDER, body.inflate(k, k), border_radius=px(7) * k)
                pygame.draw.rect(big, SURFACE, body, border_radius=px(7) * k)
        else:
            def draw(big, k):
                self._weather_icon(big, name, (big.get_width() / 2, big.get_height() / 2), self.s * k, color)
        part = self._apple_parts[key] = self._smooth(size, draw)
        return part

    def _weather_icon(self, surface, kind, center, u, color):
        """Weather symbols like Apple's: sun, cloud with rain, cloud with fog, moon. u is one point."""
        cx, cy = center
        w = max(1, round(1.6 * u))
        if kind == "CLEAR":
            pygame.draw.circle(surface, color, (cx, cy), 3.6 * u)
            for i in range(8):
                a = i * math.pi / 4
                pygame.draw.line(surface, color, (cx + math.cos(a) * 5.6 * u, cy + math.sin(a) * 5.6 * u),
                                 (cx + math.cos(a) * 7.6 * u, cy + math.sin(a) * 7.6 * u), w)
        elif kind == "NIGHT":
            pygame.draw.circle(surface, color, (cx, cy), 6.5 * u)
            pygame.draw.circle(surface, (0, 0, 0, 0), (cx + 3.6 * u, cy - 2.6 * u), 5.4 * u)
        else:
            top = cy - 2.5 * u                    # a cloud: two puffs on a rounded base
            pygame.draw.circle(surface, color, (cx - 2.6 * u, top + 1.2 * u), 3.2 * u)
            pygame.draw.circle(surface, color, (cx + 1.8 * u, top - 0.2 * u), 4.4 * u)
            base = pygame.Rect(round(cx - 7 * u), round(top + 0.5 * u), round(14 * u), round(4.4 * u))
            pygame.draw.rect(surface, color, base, border_radius=round(2.2 * u))
            if kind == "RAIN":
                for dx in (-4, 0, 4):
                    pygame.draw.line(surface, color, (cx + (dx + 0.8) * u, cy + 4 * u),
                                     (cx + (dx - 0.8) * u, cy + 7.5 * u), w)
            else:
                for i, (x0, x1) in enumerate(((-7, 5), (-4, 7))):
                    y = cy + (4.2 + i * 2.8) * u
                    pygame.draw.line(surface, color, (cx + x0 * u, y), (cx + x1 * u, y), w)

    def _apple_segments(self, surface, options, rects, box, chosen_key):
        """
        A segmented control like Apple's: a grey track and a white thumb that slides to the
        chosen option. Each option is a weather symbol, in color on the chosen one.
        """
        px, mouse = self.px, self._mouse
        now = pygame.time.get_ticks() / 1000
        dt = 0.0 if self._weather_clock is None else min(0.1, max(0.0, now - self._weather_clock))
        self._weather_clock = now
        target = rects[chosen_key].x
        if self._weather_thumb_x is None:
            self._weather_thumb_x = float(target)
        self._weather_thumb_x += (target - self._weather_thumb_x) * (1 - math.exp(-APPLE_SLIDE * dt))
        if abs(target - self._weather_thumb_x) < 0.5:
            self._weather_thumb_x = float(target)

        surface.blit(self._apple_part("track", box.size), box)
        segment_w = rects[options[0][0]].width
        thumb_left = self._weather_thumb_x
        for i, (key, _) in enumerate(options):
            rect = rects[key]
            if key != chosen_key and rect.collidepoint(mouse):
                hover = rect.inflate(-px(4), -px(4))
                pygame.draw.rect(surface, APPLE_TRACK_HOVER, hover, border_radius=px(7))
            # Thin lines between options, hidden next to the thumb (as on iOS).
            if i and abs(rect.left - thumb_left) > segment_w * 0.6 and abs(rect.left - thumb_left - segment_w) > segment_w * 0.6:
                pygame.draw.line(surface, APPLE_SEPARATOR, (rect.left, rect.top + px(8)),
                                 (rect.left, rect.bottom - px(9)), max(1, px(1)))
        thumb = self._apple_part("thumb", (segment_w + px(4), box.height + px(4)))
        surface.blit(thumb, (round(thumb_left - px(2)), box.top - px(2)))

        # Symbols only (the panel is too narrow for words too); the caption above names the choice.
        icon_size = (px(22), px(22))
        for key, _ in options:
            rect = rects[key]
            color = WEATHER_ICON_COLORS[key] if key == chosen_key else SECONDARY
            icon = self._apple_part(key, icon_size, color)
            surface.blit(icon, icon.get_rect(center=rect.center))

    def _chevron(self, surface, center, up: bool, color, size: float = 1.0):
        """A small ^ or v."""
        u = self.s * size
        cx, cy = center
        tip = -2.5 * u if up else 2.5 * u          # the point of the chevron, above or below the middle
        points = [(cx - 5 * u, cy - tip), (cx, cy + tip), (cx + 5 * u, cy - tip)]
        pygame.draw.lines(surface, color, False, points, max(2, round(2 * self.s)))

    def _check(self, surface, center, color):
        """A check mark beside the selected option."""
        u = self.s
        cx, cy = center
        pygame.draw.lines(surface, color, False,
                          [(cx - 5 * u, cy), (cx - 1.5 * u, cy + 3.5 * u), (cx + 5 * u, cy - 4 * u)],
                          max(2, round(2 * u)))

    def _action(self, surface, rect, label, icon, mouse_pos, primary=False):
        """Round button with its label underneath."""
        hover = rect.collidepoint(mouse_pos)
        center = (rect.centerx, rect.top + self.button_radius)
        if primary:
            fill, fg = (BLUE_HOVER if hover else BLUE), SURFACE
        else:
            fill, fg = (BLUE_TONAL_HOVER if hover else BLUE_TONAL), BLUE
        aa_circle(surface, fill, center, self.button_radius)
        self._icon(surface, icon, center, fg)
        label_text = self.text(label, self.label_font, BLUE)
        surface.blit(label_text, label_text.get_rect(midtop=(rect.centerx, rect.top + 2 * self.button_radius + self.px(6))))

    def _switch(self, surface, center, on: bool):
        """Material-style switch: blue thumb on a light blue track when on, grey when off."""
        px = self.px
        track = pygame.Rect(0, 0, px(34), px(14))
        track.center = center
        pygame.draw.rect(surface, TRACK_ON if on else TRACK_OFF, track, border_radius=track.height // 2)
        thumb = (track.right - px(7), track.centery) if on else (track.left + px(7), track.centery)
        aa_circle(surface, (0, 0, 0, 40), (thumb[0], thumb[1] + 1), px(10))   # soft shadow
        aa_circle(surface, BLUE if on else SURFACE, thumb, px(10))
        if not on:
            pygame.gfxdraw.aacircle(surface, round(thumb[0]), round(thumb[1]), px(10), DIVIDER)

    def _icon(self, surface, icon, center, color):
        """Small line icons in the Material style, scaled with the panel."""
        cx, cy = center
        u = self.s          # 1 point
        w = max(2, round(2 * u))
        if icon == "pause":
            for x in (cx - 5 * u, cx + 2 * u):
                pygame.draw.rect(surface, color, (round(x), round(cy - 7 * u), round(3.5 * u), round(14 * u)))
        elif icon == "play":
            pygame.draw.polygon(surface, color, [(cx - 4 * u, cy - 7 * u), (cx - 4 * u, cy + 7 * u), (cx + 7 * u, cy)])
        elif icon == "reset":
            box = pygame.Rect(0, 0, round(15 * u), round(15 * u))
            box.center = (round(cx), round(cy))
            pygame.draw.arc(surface, color, box, 0.7, 5.8, w)
            pygame.draw.polygon(surface, color, [(cx + 2 * u, cy - 10 * u), (cx + 9 * u, cy - 5 * u), (cx + 2 * u, cy - 2 * u)])
        elif icon in ("eye", "eye_off"):
            pygame.draw.ellipse(surface, color, (round(cx - 9 * u), round(cy - 5.5 * u), round(18 * u), round(11 * u)), w)
            aa_circle(surface, color, (cx, cy), 3 * u)
            if icon == "eye_off":
                pygame.draw.line(surface, color, (cx - 8 * u, cy + 7 * u), (cx + 8 * u, cy - 7 * u), w)
        elif icon == "pin":
            aa_circle(surface, color, (cx, cy - 3 * u), 6 * u)
            pygame.draw.polygon(surface, color, [(cx - 5 * u, cy - 0 * u), (cx + 5 * u, cy), (cx, cy + 8 * u)])
            aa_circle(surface, SURFACE, (cx, cy - 3 * u), 2.2 * u)
        elif icon == "search":
            pygame.draw.circle(surface, color, (round(cx - 2 * u), round(cy - 2 * u)), round(6 * u), w)
            pygame.draw.line(surface, color, (cx + 2 * u, cy + 2 * u), (cx + 7 * u, cy + 7 * u), w + 1)
        elif icon == "altitude":   # mountain with an arrow above it
            pygame.draw.polygon(surface, color, [(cx - 9 * u, cy + 7 * u), (cx - 2 * u, cy - 2 * u),
                                                 (cx + 2 * u, cy + 2 * u), (cx + 4 * u, cy),
                                                 (cx + 9 * u, cy + 7 * u)])
            pygame.draw.line(surface, color, (cx + 4 * u, cy - 4 * u), (cx + 4 * u, cy - 10 * u), w)
            pygame.draw.polygon(surface, color, [(cx + 1 * u, cy - 7 * u), (cx + 7 * u, cy - 7 * u),
                                                 (cx + 4 * u, cy - 11 * u)])
        elif icon == "person":       # head and shoulders
            aa_circle(surface, color, (cx, cy - 4 * u), 3.5 * u)
            pygame.draw.ellipse(surface, color, (round(cx - 7 * u), round(cy + 1 * u), round(14 * u), round(12 * u)))
            pygame.draw.rect(surface, SURFACE, (round(cx - 8 * u), round(cy + 8 * u), round(16 * u), round(6 * u)))
        elif icon == "clock":
            pygame.draw.circle(surface, color, (round(cx), round(cy)), round(8 * u), w)
            pygame.draw.line(surface, color, (cx, cy), (cx, cy - 5 * u), w)
            pygame.draw.line(surface, color, (cx, cy), (cx + 4 * u, cy), w)
        elif icon == "speed":
            box = pygame.Rect(0, 0, round(16 * u), round(16 * u))
            box.center = (round(cx), round(cy + 2 * u))
            pygame.draw.arc(surface, color, box, 0, 3.1416, w)
            pygame.draw.line(surface, color, (cx, cy + 2 * u), (cx + 5 * u, cy - 3 * u), w)
