"""
The operator panel on the right of the map: drone setup (battery, ceiling, launch point),
search strategy, map view style, the map tool (boost / set / exclude / fly to), what's under
the mouse, and the drone's internal dialogue.

Drawing and hit-testing only: clicks are turned into actions, e.g. ("battery", +1), that
game.py carries out on the simulation. The panel never changes a simulation itself.
"""

import pygame

from dialogue import PLAN, REPLAN, BELIEF, OBSTACLE, BATTERY, OPERATOR, FOUND
from sidebar import (make_font, SURFACE, TEXT, SECONDARY, DIVIDER, HOVER, BLUE, BLUE_TONAL,
                     BLUE_TONAL_HOVER)
from sim_config import STRATEGIES
from sim_manager import VIEW_STYLES

PANEL_WIDTH = 300   # points

TOOLS = [("boost", "Boost"), ("set", "Set %"), ("exclude", "Exclude"), ("fly", "Fly to")]
TOOL_COLORS = {
    "boost": (249, 171, 0),     # amber: likelier
    "set": (161, 66, 244),      # purple: an exact value
    "exclude": (217, 48, 37),   # red: ruled out
    "fly": (26, 115, 232),      # blue: a direct order
    "launch": (30, 142, 62),    # green: where the drone launches
    "lkp": (234, 67, 53),
}
TOOL_HINTS = {
    "boost": "Click: likelier here · Shift-drag: a box · Alt/Option-click: less likely",
    "set": "Click or Shift-drag: give each tile exactly this share",
    "exclude": "Click or Shift-drag: rule the area out · Alt/Option-click: put it back",
    "fly": "Click: fly there now · Shift-drag: sweep a box",
}
SET_VALUES = [0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
MAX_BRUSH = 5
CATEGORY_COLORS = {
    PLAN: (26, 115, 232), REPLAN: (161, 66, 244), BELIEF: (0, 137, 123), OBSTACLE: (230, 124, 0),
    BATTERY: (217, 48, 37), OPERATOR: (249, 171, 0), FOUND: (30, 142, 62),
}
CATEGORY_LABELS = {PLAN: "Plan", REPLAN: "Replan", BELIEF: "Belief", OBSTACLE: "Terrain",
                   BATTERY: "Battery", OPERATOR: "Operator", FOUND: "Sighting"}


class OperatorPanel:
    def __init__(self, width: int, height: int, left: int, scale: float = 1.0, keep=None):
        self.rect = pygame.Rect(left, 0, width, height)
        self.s = scale
        px = self.px = lambda points: round(points * scale)
        self.pad = pad = px(16)
        inner = width - 2 * pad
        self.title_font = make_font(px(16), medium=True)
        self.section_font = make_font(px(12), medium=True)
        self.body_font = make_font(px(13))
        self.small_font = make_font(px(11))
        self.value_font = make_font(px(13), medium=True)
        self._text_cache = {}

        # What the operator chose (kept when the window is resized: see keep).
        self.tool = "boost"
        self.set_index = SET_VALUES.index(0.02)
        self.brush = 1
        self.picking_launch = False
        self.scroll = 0                       # log entries scrolled back from the newest
        if keep is not None:
            self.tool, self.set_index, self.brush = keep.tool, keep.set_index, keep.brush
            self.picking_launch, self.scroll = keep.picking_launch, keep.scroll

        x0 = left + pad
        self.dashboard_rect = pygame.Rect(left + width - pad - px(96), px(12), px(96), px(28))
        y = px(50)
        self.drone_caption_y = y
        row_h, gap = px(30), px(6)
        y += px(18)
        self.rows = {}
        for name in ("battery", "altitude"):
            self.rows[name] = pygame.Rect(x0, y, inner, row_h)
            y += row_h + gap
        self.rows["launch"] = pygame.Rect(x0, y, inner, row_h)
        y += row_h + px(12)
        self.steppers = {}
        for name in ("battery", "altitude"):
            r = self.rows[name]
            self.steppers[(name, -1)] = pygame.Rect(r.right - px(92), r.top + px(3), px(24), r.height - px(6))
            self.steppers[(name, +1)] = pygame.Rect(r.right - px(26), r.top + px(3), px(24), r.height - px(6))
        r = self.rows["launch"]
        self.launch_pick_rect = pygame.Rect(r.right - px(92), r.top + px(3), px(56), r.height - px(6))
        self.launch_clear_rect = pygame.Rect(r.right - px(32), r.top + px(3), px(30), r.height - px(6))

        self.strategy_caption_y = y
        y += px(18)
        self.strategy_rects = self._segment_rects(list(STRATEGIES), x0, y, inner, px(28))
        y += px(28) + px(12)
        self.style_caption_y = y
        y += px(18)
        self.style_rects = self._segment_rects(list(VIEW_STYLES), x0, y, inner, px(28))
        y += px(28) + px(12)
        self.tool_caption_y = y
        y += px(18)
        self.tool_rects = self._segment_rects([key for key, _ in TOOLS], x0, y, inner, px(28))
        y += px(28) + px(8)
        half = (inner - px(8)) // 2
        self.option_rects = {"value": pygame.Rect(x0, y, half, px(28)),
                             "brush": pygame.Rect(x0 + half + px(8), y, half, px(28))}
        for name, r in self.option_rects.items():
            self.steppers[(name, -1)] = pygame.Rect(r.right - px(48), r.top + px(2), px(22), r.height - px(4))
            self.steppers[(name, +1)] = pygame.Rect(r.right - px(24), r.top + px(2), px(22), r.height - px(4))
        y += px(28) + px(6)
        self.hint_y = y
        y += px(30)
        self.hover_y = y
        y += px(34)
        self.divider_y = y
        self.log_caption_y = y + px(8)
        self.log_rect = pygame.Rect(left, y + px(26), width, height - (y + px(26)) - px(8))

    @staticmethod
    def _segment_rects(keys, x, y, width, height):
        w = width // len(keys)
        return {key: pygame.Rect(x + i * w, y, w if i < len(keys) - 1 else width - w * i, height)
                for i, key in enumerate(keys)}

    @property
    def set_value(self) -> float:
        return SET_VALUES[self.set_index]

    # --- Input ---

    def handle_click(self, pos, setup: bool):
        """A click on the panel. Returns an action tuple for game.py, "handled", or None (not ours)."""
        if not self.rect.collidepoint(pos):
            return None
        if self.dashboard_rect.collidepoint(pos):
            return ("dashboard",)
        for (name, direction), rect in self.steppers.items():
            if rect.collidepoint(pos):
                if name == "value":
                    self.set_index = max(0, min(len(SET_VALUES) - 1, self.set_index + direction))
                    self.tool = "set"
                    return "handled"
                if name == "brush":
                    self.brush = max(0, min(MAX_BRUSH, self.brush + direction))
                    return "handled"
                return (name, direction)
        if self.launch_pick_rect.collidepoint(pos):
            self.picking_launch = not self.picking_launch
            return ("launch_pick", self.picking_launch)
        if self.launch_clear_rect.collidepoint(pos):
            self.picking_launch = False
            return ("launch_clear",)
        for key, rect in self.strategy_rects.items():
            if rect.collidepoint(pos):
                return ("strategy", key)
        for key, rect in self.style_rects.items():
            if rect.collidepoint(pos):
                return ("style", key)
        for key, rect in self.tool_rects.items():
            if rect.collidepoint(pos):
                self.tool = key
                self.picking_launch = False
                return ("tool", key)
        return "handled"

    def handle_wheel(self, pos, direction: int) -> bool:
        """Mouse wheel over the log scrolls back through it."""
        if self.log_rect.collidepoint(pos):
            self.scroll = max(0, self.scroll + (1 if direction > 0 else -1))
            return True
        return False

    def tool_key(self, keyname: str):
        """Keyboard shortcuts for the tools: B, V (value), E, F."""
        mapping = {"b": "boost", "v": "set", "e": "exclude", "f": "fly"}
        if keyname in mapping:
            self.tool = mapping[keyname]
            self.picking_launch = False
            return True
        if keyname in ("[", "]"):
            self.brush = max(0, min(MAX_BRUSH, self.brush + (1 if keyname == "]" else -1)))
            return True
        return False

    # --- Drawing ---

    def text(self, text, font, color):
        key = (text, id(font), color)
        surf = self._text_cache.get(key)
        if surf is None:
            if len(self._text_cache) > 800:
                self._text_cache.clear()
            surf = self._text_cache[key] = font.render(text, True, color)
        return surf

    def _fit(self, text, font, width):
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "…")[0] > width:
            text = text[:-1]
        return text + "…"

    def _wrap(self, text, font, width, max_lines=4):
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
            lines = lines[:max_lines - 1] + [self._fit(" ".join(lines[max_lines - 1:]), font, width)]
        return lines

    def _button(self, surface, rect, label, mouse, enabled=True, active=False, color=BLUE):
        px = self.px
        hover = enabled and rect.collidepoint(mouse)
        fill = BLUE_TONAL_HOVER if active and hover else BLUE_TONAL if active else HOVER if hover else SURFACE
        pygame.draw.rect(surface, fill, rect, border_radius=px(6))
        pygame.draw.rect(surface, color if active else DIVIDER, rect, max(1, px(1)), border_radius=px(6))
        t = self.text(label, self.section_font, (color if active else TEXT) if enabled else DIVIDER)
        surface.blit(t, t.get_rect(center=rect.center))

    def _stepper(self, surface, name, mouse, enabled=True):
        for direction, glyph in ((-1, "–"), (+1, "+")):
            self._button(surface, self.steppers[(name, direction)], glyph, mouse, enabled)

    def _segments(self, surface, rects, labels, chosen, mouse, enabled=True, colors=None):
        px = self.px
        keys = list(rects)
        for i, key in enumerate(keys):
            rect = rects[key]
            on = key == chosen
            hover = enabled and rect.collidepoint(mouse)
            color = (colors or {}).get(key, BLUE)
            if on:
                tint = pygame.Surface(rect.size, pygame.SRCALPHA)
                tint.fill((*color, 46 if not hover else 70))
                surface.blit(tint, rect)
            elif hover:
                pygame.draw.rect(surface, HOVER, rect)
            font = self.section_font if on else self.small_font
            label = self.text(labels[key], font, (color if on else TEXT) if enabled else DIVIDER)
            surface.blit(label, label.get_rect(center=rect.center))
            if i:
                pygame.draw.line(surface, DIVIDER, rect.topleft, (rect.left, rect.bottom - 1))
        box = rects[keys[0]].union(rects[keys[-1]])
        pygame.draw.rect(surface, DIVIDER, box, max(1, px(1)), border_radius=px(6))

    def draw(self, surface, info: dict, mouse):
        """
        info: what to show, from game.py: name, setup (bool), started (bool), config (SimConfig),
        launch (text), style, hover (list of text lines), dialogue (Dialogue or None), notice.
        """
        px, pad = self.px, self.pad
        left = self.rect.left
        pygame.draw.rect(surface, SURFACE, self.rect)
        pygame.draw.line(surface, DIVIDER, self.rect.topleft, self.rect.bottomleft)
        config = info["config"]
        setup, started = info["setup"], info["started"]

        title = self._fit(info.get("name", "Simulation"), self.title_font, self.rect.width - 3 * pad - px(96))
        surface.blit(self.text(title, self.title_font, TEXT), (left + pad, px(16)))
        self._button(surface, self.dashboard_rect, "Dashboard", mouse)

        # Drone setup.
        surface.blit(self.text("Drone", self.section_font, SECONDARY), (left + pad, self.drone_caption_y))
        battery_ok = not started
        rows = [("battery", "Battery", f"{config.battery_minutes:g} min", battery_ok),
                ("altitude", "Ceiling", f"{config.max_altitude:.0f} m", True)]
        for name, label, value, enabled in rows:
            r = self.rows[name]
            surface.blit(self.text(label, self.body_font, TEXT if enabled else SECONDARY),
                         self.text(label, self.body_font, TEXT).get_rect(midleft=(r.left, r.centery)))
            v = self.text(value, self.value_font, TEXT if enabled else SECONDARY)
            surface.blit(v, v.get_rect(center=((self.steppers[(name, -1)].right + self.steppers[(name, 1)].left) // 2,
                                               r.centery)))
            self._stepper(surface, name, mouse, enabled)
        r = self.rows["launch"]
        surface.blit(self.text("Launch", self.body_font, TEXT), (r.left, r.centery - px(8)))
        launch_text = self._fit(info.get("launch", "At last seen"), self.small_font, px(110))
        surface.blit(self.text(launch_text, self.small_font, SECONDARY), (r.left + px(52), r.centery - px(7)))
        can_pick = not started
        self._button(surface, self.launch_pick_rect, "Pick", mouse, can_pick, active=self.picking_launch,
                     color=TOOL_COLORS["launch"])
        self._button(surface, self.launch_clear_rect, "×", mouse, can_pick and config.launch is not None)

        # Strategy, view style, tool.
        surface.blit(self.text("Search strategy", self.section_font, SECONDARY), (left + pad, self.strategy_caption_y))
        self._segments(surface, self.strategy_rects, STRATEGIES, config.strategy, mouse)
        surface.blit(self.text("Map view", self.section_font, SECONDARY), (left + pad, self.style_caption_y))
        self._segments(surface, self.style_rects, VIEW_STYLES, info.get("style"), mouse)
        surface.blit(self.text("Map tool" + ("  (after the last known position)" if setup else ""),
            self.section_font, SECONDARY), (left + pad, self.tool_caption_y))
        self._segments(surface, self.tool_rects, dict(TOOLS), None if self.picking_launch else self.tool, mouse,
        enabled=not setup, colors=TOOL_COLORS)
        if self.tool == 'set':
            for name, label, value in (("value", "Value", f"{self.set_value:.1%}".replace(".0%", "%")),
                                    ("brush", "Brush", str(self.brush))):
                r = self.option_rects[name]
                surface.blit(self.text(label, self.small_font, SECONDARY), (r.left, r.top + px(1)))
                v = self.text(value, self.value_font, TEXT)
                surface.blit(v, (r.left, r.bottom - v.get_height()))
                self._stepper(surface, name, mouse)
        if self.picking_launch:
            hint, color = "Click a free tile on the map to launch from there.", TOOL_COLORS["launch"]
        elif setup:
            hint, color = "Click the map to set the last known position and start.", SECONDARY
        else:
            hint, color = TOOL_HINTS[self.tool], SECONDARY
        for i, line in enumerate(self._wrap(hint, self.small_font, self.rect.width - 2 * pad, 2)):
            surface.blit(self.text(line, self.small_font, color), (left + pad, self.hint_y + i * px(14)))

        # Under the mouse.
        for i, line in enumerate((info.get("hover") or [])[:2]):
            surface.blit(self.text(self._fit(line, self.small_font, self.rect.width - 2 * pad), self.small_font,
                                   TEXT if i == 0 else SECONDARY), (left + pad, self.hover_y + i * px(15)))

        # The drone's internal dialogue, newest first.
        pygame.draw.line(surface, DIVIDER, (left, self.divider_y), (self.rect.right, self.divider_y))
        surface.blit(self.text("Drone thinking", self.section_font, SECONDARY), (left + pad, self.log_caption_y))
        dialogue = info.get("dialogue")
        entries = list(reversed(dialogue.entries)) if dialogue is not None else []
        self.scroll = min(self.scroll, max(0, len(entries) - 1))
        if self.scroll:
            more = self.text(f"↑ {self.scroll} newer", self.small_font, BLUE)
            surface.blit(more, more.get_rect(topright=(self.rect.right - pad, self.log_caption_y)))
        clip = surface.get_clip()
        surface.set_clip(self.log_rect)
        y = self.log_rect.top
        width = self.rect.width - 2 * pad - px(44)
        for entry in entries[self.scroll:]:
            if y > self.log_rect.bottom:
                break
            color = CATEGORY_COLORS.get(entry.category, SECONDARY)
            stamp = self.text(entry.stamp, self.small_font, SECONDARY)
            surface.blit(stamp, (left + pad, y))
            pygame.draw.circle(surface, color, (left + pad + px(38), y + px(7)), px(3))
            lines = self._wrap(entry.text, self.small_font, width, 4)
            for i, line in enumerate(lines):
                surface.blit(self.text(line, self.small_font, TEXT), (left + pad + px(46), y + i * px(14)))
            y += max(1, len(lines)) * px(14) + px(7)
        if not entries:
            surface.blit(self.text("Notes appear here once the mission starts.", self.small_font, SECONDARY),
                         (left + pad, y))
        surface.set_clip(clip)
