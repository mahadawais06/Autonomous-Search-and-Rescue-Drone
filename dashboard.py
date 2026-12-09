"""
The multi-simulation dashboard: a card for every simulation (mini map, state, key numbers,
controls), a top bar to run, pause, fast-forward, restyle and experiment with them, and a
comparison table of their results.

Drawing and hit-testing only: clicks become actions, e.g. ("open", entry), that game.py
carries out through the SimulationManager.
"""

import math

import numpy as np
import pygame

import minimap
from sidebar import (make_font, SURFACE, TEXT, SECONDARY, DIVIDER, HOVER, BLUE, BLUE_TONAL,
                     BLUE_TONAL_HOVER, GREEN, AMBER, RED, WINDOW_BG)
from sim_config import STRATEGIES
from sim_manager import VIEW_STYLES, SPEEDS, COMPARE_COLUMNS, EXPERIMENTS
from simulation import BATTERY_OUTCOMES

STATE_COLORS = {"Found": GREEN, "Running": BLUE, "Returning": AMBER, "Ready": SECONDARY,
                "Paused": AMBER, "Landed": AMBER, "Lost": RED, "Out of Battery": RED,
                "Aborted": RED, "Setup": SECONDARY}
# Which way is better for each compared number (for highlighting the best simulation).
BEST = {"time_to_find": min, "area_covered": max, "battery_used": min, "replans": min,
        "probability_cleared": max, "distance_flown": min}


def fmt(key, value) -> str:
    if value is None:
        return "—"
    if key == "time_to_find":
        return f"{value:.1f}"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


class Dashboard:
    def __init__(self, scale: float = 1.0):
        self.s = scale
        px = self.px = lambda points: round(points * scale)
        self.title_font = make_font(px(20), medium=True)
        self.head_font = make_font(px(14), medium=True)
        self.body_font = make_font(px(12))
        self.small_font = make_font(px(11))
        self.button_font = make_font(px(12), medium=True)
        self.compare = False
        self.scroll = 0
        self.selected = None          # entry id
        self.fast_forward = False
        self.message = ""
        self._pictures = {}           # entry id -> (key, surface)
        self._buttons = []            # (rect, action) hit boxes for this frame
        self._texts = {}

    # --- Helpers ---

    def text(self, text, font, color):
        key = (text, id(font), color)
        surf = self._texts.get(key)
        if surf is None:
            if len(self._texts) > 1500:
                self._texts.clear()
            surf = self._texts[key] = font.render(str(text), True, color)
        return surf

    def _fit(self, text, font, width):
        if font.size(text)[0] <= width:
            return text
        while text and font.size(text + "…")[0] > width:
            text = text[:-1]
        return text + "…"

    def button(self, surface, rect, label, action, mouse, active=False, enabled=True, color=BLUE):
        px = self.px
        hover = enabled and rect.collidepoint(mouse)
        fill = (BLUE_TONAL_HOVER if hover else BLUE_TONAL) if active else (HOVER if hover else SURFACE)
        pygame.draw.rect(surface, fill, rect, border_radius=px(6))
        pygame.draw.rect(surface, color if active else DIVIDER, rect, max(1, px(1)), border_radius=px(6))
        t = self.text(self._fit(label, self.button_font, rect.width - px(8)), self.button_font,
                      (color if active else TEXT) if enabled else DIVIDER)
        surface.blit(t, t.get_rect(center=rect.center))
        if enabled:
            self._buttons.append((rect, action))

    def _row(self, surface, x, y, items, mouse, h=None):
        """Buttons left to right from x: items are (label, action, active, enabled). Returns the end x."""
        px = self.px
        h = h or px(30)
        for label, action, active, enabled in items:
            w = self.button_font.size(label)[0] + px(22)
            self.button(surface, pygame.Rect(x, y, w, h), label, action, mouse, active, enabled)
            x += w + px(6)
        return x

    # --- Input ---

    def handle_event(self, event):
        """Returns an action tuple, or None."""
        if event.type == pygame.MOUSEWHEEL:
            self.scroll = max(0, self.scroll - event.y * self.px(40))
            return None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, action in reversed(self._buttons):
                if rect.collidepoint(event.pos):
                    return action
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_TAB, pygame.K_ESCAPE):
                return ("back",)
            if event.key == pygame.K_c:
                return ("compare",)
        return None

    # --- Drawing ---

    def draw(self, surface, manager, focused, mouse):
        px = self.px
        self._buttons = []
        surface.fill(WINDOW_BG)
        width, height = surface.get_size()
        bar = pygame.Rect(0, 0, width, px(104))
        pygame.draw.rect(surface, SURFACE, bar)
        pygame.draw.line(surface, DIVIDER, bar.bottomleft, bar.bottomright)
        pad = px(16)
        surface.blit(self.text("Simulations", self.title_font, TEXT), (pad, px(14)))
        running = sum(1 for e in manager.entries if not e.paused and not e.finished and e.sim.mission)
        sub = f"{len(manager.entries)} simulations · {running} running"
        surface.blit(self.text(sub, self.small_font, SECONDARY), (pad, px(42)))

        x = pad + px(190)
        x = self._row(surface, x, px(14), [
            ("Back to map", ("back",), False, focused is not None),
            ("+ New simulation", ("new",), False, True),
            ("Run all", ("run_all",), False, True),
            ("Pause all", ("pause_all",), False, True),
            ("Remove all", ("remove_all",), False, bool(manager.entries)),
            ("Fast-forward" + (" (on)" if self.fast_forward else ""), ("fast",), self.fast_forward, True),
            ("Table" if not self.compare else "Cards", ("compare",), self.compare, True),
            ("Export CSV", ("export",), False, bool(manager.entries)),
        ], mouse)
        # Second row: speed, global style, experiments.
        y2 = px(60)
        surface.blit(self.text("Speed", self.small_font, SECONDARY), (pad, y2 + px(8)))
        speeds = {entry.speed for entry in manager.entries}
        active_speed = next(iter(speeds)) if len(speeds) == 1 else None
        x = self._row(surface, pad + px(40), y2,
                      [(f"{s}x", ("speed", s), s == active_speed, True) for s in SPEEDS], mouse)
        surface.blit(self.text("View", self.small_font, SECONDARY), (x + px(10), y2 + px(8)))
        x = self._row(surface, x + px(44), y2,
                      [("Own", ("style", None), manager.global_style is None, True)]
                      + [(label, ("style", key), manager.global_style == key, True)
                         for key, label in VIEW_STYLES.items()], mouse)
        selected = self._selected(manager)
        surface.blit(self.text("Experiment on selected", self.small_font, SECONDARY), (x + px(10), y2 + px(8)))
        x = self._row(surface, x + px(150), y2,
                      [(title, ("experiment", kind), False, selected is not None and selected.sim.mission is not None)
                       for kind, (title, _, _) in EXPERIMENTS.items()], mouse)
        if self.message:
            m = self.text(self._fit(self.message, self.small_font, width - 2 * pad), self.small_font, BLUE)
            surface.blit(m, m.get_rect(bottomright=(width - pad, bar.bottom - px(4))))

        area = pygame.Rect(0, bar.bottom, width, height - bar.bottom)
        clip = surface.get_clip()
        surface.set_clip(area)
        if not manager.entries:
            t = self.text("No simulations yet: click “New simulation”.", self.head_font, (200, 200, 205))
            surface.blit(t, t.get_rect(center=area.center))
        elif self.compare:
            self._draw_table(surface, manager, area, mouse)
        else:
            self._draw_cards(surface, manager, area, focused, mouse)
        surface.set_clip(clip)

    def _selected(self, manager):
        return next((e for e in manager.entries if e.id == self.selected), None)

    def _draw_cards(self, surface, manager, area, focused, mouse):
        px = self.px
        pad = px(16)
        cols = max(1, area.width // px(380))
        card_w = (area.width - pad * (cols + 1)) // cols
        map_h = min(px(230), round(card_w * 0.62))
        card_h = px(36) + map_h + px(96) + px(40)
        rows = math.ceil(len(manager.entries) / cols)
        self.scroll = min(self.scroll, max(0, rows * (card_h + pad) + pad - area.height))
        for i, entry in enumerate(manager.entries):
            r, c = divmod(i, cols)
            rect = pygame.Rect(area.left + pad + c * (card_w + pad), area.top + pad + r * (card_h + pad) - self.scroll,
                               card_w, card_h)
            if rect.bottom < area.top or rect.top > area.bottom:
                continue
            self._draw_card(surface, manager, entry, rect, map_h, focused, mouse)

    def _draw_card(self, surface, manager, entry, rect, map_h, focused, mouse):
        px = self.px
        sim = entry.sim
        selected = entry.id == self.selected
        pygame.draw.rect(surface, SURFACE, rect, border_radius=px(10))
        if selected:
            pygame.draw.rect(surface, BLUE, rect, max(2, px(2)), border_radius=px(10))
        self._buttons.append((rect, ("select", entry)))      # clicking the card selects it (buttons first)
        inner = rect.inflate(-px(24), 0)
        state = "Out of Battery" if sim.outcome in BATTERY_OUTCOMES else entry.state_label()
        chip = self.text(state, self.button_font, STATE_COLORS.get(state, SECONDARY))
        chip_rect = chip.get_rect(topright=(inner.right, rect.top + px(11)))
        name = self._fit(entry.name + ("  ●" if entry is focused else ""), self.head_font,
                         inner.width - chip.get_width() - px(12))
        surface.blit(self.text(name, self.head_font, TEXT), (inner.left, rect.top + px(10)))
        surface.blit(chip, chip_rect)

        # Mini map in the simulation's style.
        style = manager.style_for(entry)
        map_rect = pygame.Rect(inner.left, rect.top + px(36), inner.width, map_h)
        pygame.draw.rect(surface, (30, 32, 36), map_rect, border_radius=px(6))
        w, h = sim.terrain.width, sim.terrain.height
        tile = min(map_rect.width / w, map_rect.height / h)
        shown = pygame.Rect(0, 0, round(w * tile), round(h * tile))
        shown.center = map_rect.center
        key = minimap.style_key(sim, style) + (shown.size,)
        cached = self._pictures.get(entry.id)
        if cached is None or cached[0] != key:
            small = pygame.surfarray.make_surface(minimap.style_rgb(sim, style).swapaxes(0, 1))
            cached = self._pictures[entry.id] = (key, pygame.transform.scale(small, shown.size))
        surface.blit(cached[1], shown)
        self._draw_marks(surface, sim, shown, tile)

        # Settings and numbers.
        y = map_rect.bottom + px(8)
        config = sim.config
        settings = f"{STRATEGIES.get(config.strategy)} · {config.battery_minutes:g} min · ceiling {config.max_altitude:.0f} m"
        if entry.note:
            settings = entry.note + " · " + settings
        surface.blit(self.text(self._fit(settings, self.small_font, inner.width), self.small_font, SECONDARY),
                     (inner.left, y))
        m = sim.metrics()
        stats = [("Time", f"{sim.elapsed:.0f} s"), ("Found", fmt("time_to_find", m["time_to_find"]) + (" s" if m["time_to_find"] else "")),
                 ("Area", f"{m['area_covered']:.0f}%"), ("Battery", f"{sim.battery.percent:.0f}%"),
                 ("Replans", str(m["replans"])), ("P(clear)", f"{m['probability_cleared']:.0f}%")]
        col_w = inner.width // 3
        for i, (label, value) in enumerate(stats):
            cx = inner.left + (i % 3) * col_w
            cy = y + px(18) + (i // 3) * px(30)
            surface.blit(self.text(label, self.small_font, SECONDARY), (cx, cy))
            surface.blit(self.text(value, self.head_font, TEXT), (cx, cy + px(12)))
        latest = sim.dialogue.entries[-1].text if sim.dialogue.entries else ""
        if latest:
            surface.blit(self.text(self._fit("“" + latest + "”", self.small_font, inner.width), self.small_font,
                                   SECONDARY), (inner.left, y + px(78)))

        # Controls.
        by = rect.bottom - px(36)
        run_label = "Pause" if not entry.paused else ("Start" if entry.ready else "Resume")
        self._row(surface, inner.left, by, [
            ("Open", ("open", entry), False, True),
            (run_label, ("toggle", entry), False, sim.mission is not None and not entry.finished),
            ("Reset", ("reset", entry), False, sim.mission is not None),
            ("Clone", ("clone", entry), False, sim.mission is not None),
            ("Remove", ("remove", entry), False, len(self._buttons) >= 0),
        ], mouse, h=px(28))

    def _draw_marks(self, surface, sim, shown, tile):
        px = self.px
        to_screen = lambda t: (shown.left + (t[0] + 0.5) * tile, shown.top + (t[1] + 0.5) * tile)
        if sim.mission is None:
            return
        path = sim.traveled_path[-600:]
        if len(path) > 1:
            pygame.draw.lines(surface, (255, 255, 255), False, [to_screen(t) for t in path], max(1, px(1)))
        if sim.lkp is not None:
            pygame.draw.circle(surface, (234, 67, 53), to_screen(sim.lkp), max(3, tile * 0.9), max(1, px(2)))
        pygame.draw.circle(surface, (30, 142, 62), to_screen(sim.start), max(2, tile * 0.6))
        if sim.mission.found is not None:
            pygame.draw.circle(surface, (255, 255, 255), to_screen(sim.mission.found), max(4, tile * 1.2))
            pygame.draw.circle(surface, GREEN, to_screen(sim.mission.found), max(3, tile * 0.9))
        d = to_screen(sim.drone_draw_pos())
        pygame.draw.circle(surface, (20, 20, 20), d, max(4, tile * 0.9))
        pygame.draw.circle(surface, (66, 133, 244), d, max(3, tile * 0.65))

    def _draw_table(self, surface, manager, area, mouse):
        px = self.px
        pad = px(16)
        rows = manager.comparison()
        columns = [("name", "Simulation"), ("note", "Varies"), ("strategy", "Strategy"),
                   ("battery_min", "Battery (min)"), ("ceiling_m", "Ceiling (m)")] + COMPARE_COLUMNS
        # Each column as wide as its heading or its widest value.
        widths = []
        for key, heading in columns:
            values = [str(r.get(key) or "—") if key in ("name", "note", "strategy") else fmt(key, r.get(key))
                      for r in rows]
            widest = max([self.button_font.size(heading)[0]] + [self.button_font.size(v)[0] for v in values])
            widths.append(min(px(220), widest + px(16)))
        total = sum(widths)
        scale = min(1.0, (area.width - 2 * pad) / total)
        widths = [round(w * scale) for w in widths]
        table = pygame.Rect(area.left + pad, area.top + pad, sum(widths), px(30) * (len(rows) + 1) + px(40))
        pygame.draw.rect(surface, SURFACE, table.inflate(px(8), px(8)), border_radius=px(8))
        y = table.top
        x = table.left
        for (key, heading), w in zip(columns, widths):
            surface.blit(self.text(self._fit(heading, self.button_font, w - px(6)), self.button_font, SECONDARY), (x, y + px(6)))
            x += w
        y += px(30)
        pygame.draw.line(surface, DIVIDER, (table.left, y - px(2)), (table.right, y - px(2)))
        best = {}
        finished = [r for r in rows if r["state"] not in ("Setup", "Ready")]
        for key, pick in BEST.items():
            values = [r[key] for r in finished if r.get(key) is not None]
            if key == "time_to_find":
                values = [r[key] for r in finished if r["found"] and r[key] is not None]
            if values:
                best[key] = pick(values)
        for row in rows:
            x = table.left
            for (key, _), w in zip(columns, widths):
                value = row.get(key)
                text = fmt(key, value) if key not in ("name", "note", "strategy") else (value or "—")
                if key == "battery_min":
                    text = f"{value:g}"
                if key == "ceiling_m":
                    text = f"{value:.0f}"
                win = key in best and value is not None and value == best[key] and len(finished) > 1
                color = GREEN if win else (STATE_COLORS.get(value, TEXT) if key == "state" else TEXT)
                font = self.button_font if win or key == "name" else self.body_font
                surface.blit(self.text(self._fit(str(text), font, w - px(6)), font, color), (x, y + px(6)))
                x += w
            y += px(30)
        note = ("Best value in each column is green (only simulations that have run count). "
                "Clone a simulation or use an experiment preset to compare one change at a time.")
        surface.blit(self.text(self._fit(note, self.small_font, table.width), self.small_font, SECONDARY),
                     (table.left, y + px(10)))
