"""
Pygame front end for the search-and-rescue simulation.

Controls (map):
    Left click          use the map tool (Boost / Set % / Exclude / Fly to, on the right panel)
    Shift- or right-drag
    (Ctrl/Cmd-drag)     use the map tool on a box
    Alt/Option-click    the tool's opposite: less likely / put an excluded area back
    Left drag           move the map;  wheel or +/- zoom
    B / V / E / F       Boost / Set % (value) / Exclude / Fly to;  [ ]  brush size
    Tab or D            the dashboard of all simulations
    P                   clear queued fly-to targets
    1 / 2               elevation colors / contour lines
    3 / 4               target backlog / searched tiles
    5                   probability colors
    6                   planned A* route
    X                   abort the current mission
    Space               generate a new map and start a new mission
    Esc                 quit

The window can be resized or maximized.

Run with:  python game.py
"""

import ctypes
import os
import sys
import time
import pygame

from config import (SCREEN_HEIGHT, SIDEBAR_WIDTH, FPS, WINDOW_TITLE,
                    MAP_WIDTH, MAP_HEIGHT, MAX_FRAME_DT)
from dashboard import Dashboard
from operator_panel import PANEL_WIDTH, TOOL_COLORS
from renderer import Renderer, IMAGE_DIR, WHEEL_ZOOM_STEP, BUTTON_ZOOM_STEP
from resources import resource_path
from sidebar import MIN_HEIGHT
from sim_config import clamp_battery_minutes, clamp_max_altitude
from sim_manager import SimulationManager
from simulation import Simulation, OUTCOME_ABORTED
from weather import next_weather

# Number keys that switch map layers on and off (see Renderer.views).
DRAG_THRESHOLD = 6      # pixels the mouse must move with the button down before a click becomes a drag
MAP_SIZE_SETTLE = 0.5   # seconds after the last map-size change before the new map is made
ZOOM_IN_KEYS = (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS)
ZOOM_OUT_KEYS = (pygame.K_MINUS, pygame.K_KP_MINUS)

VIEW_KEYS = {
    pygame.K_1: "elevation",
    pygame.K_2: "contours",
    pygame.K_3: "targets",
    pygame.K_4: "searched",
    pygame.K_5: "probability",
    pygame.K_6: "route",
}


MIN_WINDOW = (980, MIN_HEIGHT)   # points; smaller than this, the panels and map get cramped
BATTERY_STEPS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 45, 60)   # minutes, for the - / + buttons
ALTITUDE_STEP = 25.0             # metres per - / + click on the ceiling
LESS_LIKELY = 1 / 3              # Alt/Option-click with the Boost tool: this many times as likely
EXPORT_DIR = "experiments"       # comparison tables are saved here (see export_dir)
TOOL_KEYS = {pygame.K_b: "b", pygame.K_v: "v", pygame.K_e: "e", pygame.K_f: "f",
             pygame.K_LEFTBRACKET: "[", pygame.K_RIGHTBRACKET: "]"}


def box_modifier(mods: int) -> bool:
    """Shift, Ctrl or Cmd held: a left drag draws a box instead of moving the map (Ctrl-click
    is a right click on a Mac trackpad; Cmd too, for one-button mice)."""
    return bool(mods & (pygame.KMOD_SHIFT | pygame.KMOD_CTRL | pygame.KMOD_META))


def alt_held(mods: int) -> bool:
    return bool(mods & pygame.KMOD_ALT)


def step_battery(minutes: float, direction: int) -> float:
    """The next battery size up or down the BATTERY_STEPS ladder."""
    if direction > 0:
        bigger = [m for m in BATTERY_STEPS if m > minutes + 1e-9]
        return clamp_battery_minutes(bigger[0] if bigger else BATTERY_STEPS[-1])
    smaller = [m for m in BATTERY_STEPS if m < minutes - 1e-9]
    return clamp_battery_minutes(smaller[-1] if smaller else BATTERY_STEPS[0])


def export_dir() -> str:
    """
    Where comparison tables are saved: experiments/ in the project when run from source; in
    Documents when run as a built app (a macOS .app starts in "/", which isn't writable).
    """
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.expanduser("~"), "Documents", "Bear Grylls Bot")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), EXPORT_DIR)


def use_real_pixels() -> float:
    """
    On Windows with display scaling (e.g. 125%), an app that doesn't say it
    handles high-DPI screens gets drawn small and then stretched, which blurs
    everything. Say we handle it, so the window gets real pixels.
    Returns the screen's scale (1.0 at 100%, 1.25 at 125%, ...) for sizing the UI.
    """
    if sys.platform != "win32":
        return 1.0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor DPI aware
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()     # older Windows
        except (AttributeError, OSError):
            return 1.0
    try:
        return ctypes.windll.user32.GetDpiForSystem() / 96
    except (AttributeError, OSError):
        return 1.0


class Game:
    """
    Owns the window and main loop: input -> simulation update -> render.

    Every simulation lives in self.manager; self.entry is the one shown full-size (self.sim is
    its Simulation). Modes: "setup" (choosing the map and the last known position), "sim" (the
    search, with the operator panel on the right) and "dashboard" (every simulation at once).
    All running simulations advance every frame, whichever one is on screen.
    """

    def __init__(self, seed=None):
        self.ui_scale = use_real_pixels()   # before pygame opens the window
        pygame.init()
        pygame.display.set_caption(WINDOW_TITLE)
        pygame.display.set_icon(pygame.image.load(resource_path(os.path.join("images", "icon.png"))))
        self.screen = pygame.display.set_mode(self.start_size(), pygame.RESIZABLE)
        self.set_minimum_size()
        self.clock = pygame.time.Clock()
        self.running = True
        self.probability_map = None
        self.selecting = None
        self.select_end = None
        self.renderer = Renderer(self.screen, MAP_WIDTH, MAP_HEIGHT, SIDEBAR_WIDTH,
                                 ui_scale=self.ui_scale, background_bake=True, right_width=PANEL_WIDTH)
        self.dashboard = Dashboard(self.ui_scale)
        self.manager = SimulationManager(log=print)
        self.entry = None
        self.sim = None
        self.mode = "setup"
        self._size_changed_at = None
        self._press = None        # where the left button went down on the map (a click or a drag)
        self._panning = False
        self._last_drag = None
        self._box_button = None   # which mouse button is drawing a box (3, or 1 with Shift/Ctrl/Cmd)
        self._box_alt = False
        self.frame_times = []   # seconds per frame, for the FPS report on exit (PBI-10)
        self._activate(self.manager.add(self._new_sim(seed), paused=True))

    # --- Simulations ---

    def _new_sim(self, seed=None, width=None, height=None, landscape=None) -> Simulation:
        """A simulation of a new map, set up from the setup screen's choices."""
        panel = self.renderer.panel
        width = width or (panel.map_size[0] if self.sim is not None else MAP_WIDTH)
        height = height or (panel.map_size[1] if self.sim is not None else MAP_HEIGHT)
        landscape = dict(landscape if landscape is not None else panel.landscape)
        sim = Simulation(width, height, seed=seed, landscape=landscape)
        sim.requested_size = (width, height)            # map size picked on the setup screen
        sim.requested_landscape = dict(landscape)       # forest, fields, trails
        sim.weather = panel.weather
        sim.person_type = panel.selected_person_type
        sim.elapsed_minutes = panel.elapsed_minutes
        sim.setup_elapsed_hours = panel.elapsed_minutes / 60.0
        return sim

    def _activate(self, entry):
        """Show entry full-size (setup screen if it has no mission yet)."""
        self.entry = entry
        self.sim = entry.sim
        sim = self.sim
        if not hasattr(sim, "requested_size"):
            sim.requested_size = (sim.terrain.width, sim.terrain.height)
            sim.requested_landscape = dict(sim.landscape)
        r = self.renderer
        if (r.map_width, r.map_height) != (sim.terrain.width, sim.terrain.height):
            r.set_map_size(sim.terrain.width, sim.terrain.height)
        r.probability_map = sim.probability_map
        r.p_max = max(max(row) for row in sim.probability_map) if sim.probability_map else None
        r.set_style(self.manager.style_for(entry))
        r.panel.map_size = list(sim.requested_size)
        if r.operator is not None:
            r.operator.picking_launch = False
            r.operator.scroll = 0
        self.selecting = self.select_end = None
        self._size_changed_at = None
        self.mode = "setup" if sim.mission is None else "sim"
        if sim.mission is None:
            sim.paused = False        # nothing to pause yet; the entry stays paused until the mission starts
        self.dashboard.selected = entry.id

    def _replace_sim(self, sim):
        """The active entry gets a new simulation (e.g. a new map)."""
        self.sim = sim
        if self.entry is not None:
            self.entry.sim = sim
            self.entry.paused = True
        sim.paused = False

    def _restart_setup(self):
        """A new random map for the active simulation, back to choosing the last known position."""
        self.renderer.probability_map = None
        self.renderer.p_max = None
        self.sim.regenerate()
        if self.entry is not None:
            self.entry.paused = True
        self.sim.paused = False
        self.mode = "setup"

    @property
    def paused(self) -> bool:
        return bool(getattr(self.sim, "paused", False))

    def toggle_pause(self):
        if self.entry is not None:
            self.manager.set_paused(self.entry, not self.entry.paused)
        else:
            self.sim.paused = not self.sim.paused

    # --- Window ---

    def start_size(self) -> tuple:
        """
        A window the map fits exactly, with no empty space around it: both panels plus
        whole tiles. SCREEN_HEIGHT tall if the screen allows, never more than 90% of it.
        (On a screen too small for that, the window keeps its minimum height instead.)
        """
        desktop_w, desktop_h = pygame.display.get_desktop_sizes()[0]
        panel = round(SIDEBAR_WIDTH * self.ui_scale) + round(PANEL_WIDTH * self.ui_scale)
        tile = int(min(SCREEN_HEIGHT * self.ui_scale / MAP_HEIGHT,
                       0.9 * desktop_h / MAP_HEIGHT,
                       (0.9 * desktop_w - panel) / MAP_WIDTH))
        tile = max(4, tile)
        min_height = min(round(MIN_WINDOW[1] * self.ui_scale), round(0.9 * desktop_h))
        return panel + tile * MAP_WIDTH, max(tile * MAP_HEIGHT, min_height)

    def set_minimum_size(self):
        try:   # pygame 2.5+
            window = pygame.Window.from_display_module()
            window.minimum_size = tuple(round(v * self.ui_scale) for v in MIN_WINDOW)
        except (AttributeError, pygame.error):
            pass

    def handle_window_event(self, event) -> bool:
        """Window resized or maximized: lay the screen out again. Returns True if handled."""
        if event.type != pygame.VIDEORESIZE:
            return False
        self.screen = pygame.display.get_surface()
        self.renderer.resize(self.screen)
        return True

    # --- The search (mode "sim") ---

    def handle_events(self):
        for event in pygame.event.get():
            if self.handle_window_event(event):
                continue
            if event.type == pygame.QUIT:
                self.running = False
                continue
            if event.type == pygame.KEYDOWN and event.key == pygame.K_x:
                if self.sim.mission is not None and self.sim.mission_summary is None:
                    self.sim.end_mission(OUTCOME_ABORTED, "Mission aborted.")
                continue
            if getattr(self, "mode", "sim") == "dashboard":
                self.handle_dashboard_event(event)
                continue
            if self.handle_operator_event(event):
                continue
            if self.handle_box_event(event):
                continue
            result = self.handle_map_mouse(event)
            if result == "handled":
                continue
            if isinstance(result, tuple):         # a left click on the map: use the map tool there
                tile = self.renderer.screen_to_tile(result[1])
                if tile is not None:
                    self.use_tool(tile, alt=alt_held(pygame.key.get_mods()))
                continue
            if event.type == pygame.KEYDOWN:
                self.handle_key(event)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                r = self.renderer
                if r.debug_button_hb.collidepoint(event.pos):
                    r.toggle_debug()
                elif r.pause_button_hb.collidepoint(event.pos):
                    self.toggle_pause()   # stops (or resumes) this simulation; the sidebar shows speed 0
                elif r.reset_button_hb.collidepoint(event.pos):
                    self._restart_setup()
                elif r.view_at(event.pos):
                    r.toggle_view(r.view_at(event.pos))

    def handle_key(self, event):
        key = event.key
        r = self.renderer
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_SPACE:
            self._restart_setup()
        elif key in (pygame.K_TAB, pygame.K_d):
            self.mode = "dashboard"
        elif key in VIEW_KEYS:
            r.toggle_view(VIEW_KEYS[key])
        elif key == pygame.K_p:
            self.sim.clear_targets()
        elif key == pygame.K_g:
            r.toggle_coords()
        # elif key == pygame.K_w:
        #     self.sim.set_weather(next_weather(self.sim.weather))
        elif key in ZOOM_IN_KEYS or key in ZOOM_OUT_KEYS:
            self.zoom_key(key)
        elif key in TOOL_KEYS and r.operator is not None:
            r.operator.tool_key(TOOL_KEYS[key])

    def handle_operator_event(self, event) -> bool:
        """Clicks and scrolling on the operator panel (right). Returns True if it was for the panel."""
        panel = self.renderer.operator
        if panel is None:
            return False
        if event.type == pygame.MOUSEWHEEL:
            return panel.handle_wheel(pygame.mouse.get_pos(), event.y)
        if event.type != pygame.MOUSEBUTTONDOWN or event.button not in (1, 3):
            return False
        action = panel.handle_click(event.pos, setup=self.mode == "setup")
        if action is None:
            return False
        if isinstance(action, tuple):
            self.operator_action(action)
        return True

    def operator_action(self, action):
        """Carry out what the operator chose on the right panel."""
        sim, kind = self.sim, action[0]
        message = ""
        if kind == "dashboard":
            self.mode = "dashboard"
        elif kind == "battery":
            _, message = sim.set_battery_minutes(step_battery(sim.config.battery_minutes, action[1]))
        elif kind == "altitude":
            ok, message = sim.set_max_altitude(clamp_max_altitude(sim.config.max_altitude + action[1] * ALTITUDE_STEP))
            if not ok:
                message = ""                      # the simulation already shows why
        elif kind == "launch_pick":
            if sim.started:
                self.renderer.operator.picking_launch = False
                message = "The launch point can only be changed before the mission starts."
        elif kind == "launch_clear":
            _, message = sim.set_launch(None)
        elif kind == "strategy":
            _, message = sim.set_strategy(action[1])
        elif kind == "style":
            if self.manager.global_style is not None:
                self.manager.global_style = action[1]
            elif self.entry is not None:
                self.entry.view_style = action[1]
            self.renderer.set_style(action[1])
        if message:
            sim.show_notice(message)

    def handle_box_event(self, event) -> bool:
        """
        Drawing a box with the map tool: right-drag, or left-drag with Shift, Ctrl or Cmd held
        (Ctrl-click is how a Mac trackpad right-clicks). Returns True if the event was for the box.
        """
        r = self.renderer
        if event.type == pygame.MOUSEBUTTONDOWN and self._box_button is None:
            mods = pygame.key.get_mods()
            if event.button == 3 or (event.button == 1 and box_modifier(mods)):
                if not r.view_rect.collidepoint(event.pos) or r.zoom_button_at(event.pos) is not None:
                    return False
                tile = r.screen_to_tile(event.pos)
                if tile is None:
                    return False
                self._box_button, self._box_alt = event.button, alt_held(mods)
                self.selecting = self.select_end = tile
                return True
            return False
        if self._box_button is None:
            return False
        if event.type == pygame.MOUSEMOTION:
            tile = r.screen_to_tile(event.pos)
            if tile is not None:
                self.select_end = tile
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == self._box_button:
            start, end, button = self.selecting, self.select_end, self._box_button
            self.selecting = self.select_end = None
            self._box_button = None
            if start is not None and end is not None:
                if start == end and button == 1:
                    self.use_tool(start, alt=self._box_alt)
                else:
                    self.use_tool(start, corner=end, alt=self._box_alt)
            return True
        return False

    def current_tool(self) -> str:
        panel = self.renderer.operator
        if panel is None:
            return "fly"
        return "launch" if panel.picking_launch else panel.tool

    def use_tool(self, tile, corner=None, alt=False):
        """The operator clicked (or drew a box over) the map with the current tool."""
        sim, panel = self.sim, self.renderer.operator
        tool = self.current_tool()
        if tool == "launch":
            ok, message = sim.set_launch(tile)
            sim.show_notice(message)
            if ok:
                panel.picking_launch = False
            return
        if tool == "fly":
            if corner is not None:
                x0, x1 = sorted((tile[0], corner[0]))
                y0, y1 = sorted((tile[1], corner[1]))
                sim.search_box((x0, y0), (x1, y1))
            else:
                t0 = time.perf_counter()
                sim.push_target([tile])
                print(f"[perf] click {tile}: path planned in {(time.perf_counter() - t0) * 1000:.1f} ms")
            return
        tiles = sim.tool_tiles(tile, panel.brush if panel is not None else 0, corner)
        if tool == "boost":
            sim.boost_area(tiles, LESS_LIKELY if alt else 3.0)
        elif tool == "set":
            sim.set_area_probability(tiles, panel.set_value)
        elif tool == "exclude":
            if alt:
                sim.include_area(tiles)
            else:
                sim.exclude_area(tiles)

    def hover_lines(self, tile) -> list:
        """What's under the mouse, for the operator panel."""
        if tile is None:
            return []
        sim, terrain = self.sim, self.sim.terrain
        lines = [f"{tile}  {terrain.describe(tile)}"]
        blocked = terrain.blocked_by(tile)
        if blocked:
            second = f"Obstacle: {blocked}, above the {terrain.max_altitude:.0f} m ceiling"
        elif sim.belief is not None:
            x, y = tile
            if sim.belief.excluded[y, x]:
                second = "Excluded by the operator"
            else:
                second = f"Probability {sim.belief.p[y, x]:.2%} · searched {1 - sim.belief.miss[y, x]:.0%}"
        else:
            second = "Open to fly over"
        return lines + [second]

    def update_tool_preview(self):
        """Show which tiles the map tool would touch, and give the box the tool's color."""
        r = self.renderer
        tool = self.current_tool()
        r.select_color = TOOL_COLORS.get(tool)
        r.tool_preview = None
        if self.mode == "dashboard" or self.selecting is not None or tool == "fly":
            return
        if self.mode == "setup" and tool != "launch":
            return
        pos = pygame.mouse.get_pos()
        if not r.view_rect.collidepoint(pos) or r.operator is None:
            return
        tile = r.screen_to_tile(pos)
        if tile is None:
            return
        radius = 0 if tool == "launch" else r.operator.brush
        r.tool_preview = (self.sim.tool_tiles(tile, radius), TOOL_COLORS[tool])

    def panel_info(self) -> dict:
        sim, r = self.sim, self.renderer
        launch = sim.config.launch
        tile = r.screen_to_tile(pygame.mouse.get_pos()) if r.view_rect.collidepoint(pygame.mouse.get_pos()) else None
        if launch is not None:
            launch_text = f"({launch[0]}, {launch[1]})"
        elif sim.mission is not None:
            launch_text = f"Last seen ({sim.start[0]}, {sim.start[1]})"
        else:
            launch_text = "At last seen"
        return {
            "name": self.entry.name if self.entry is not None else "Simulation",
            "setup": self.mode == "setup",
            "started": sim.started,
            "config": sim.config,
            "launch": launch_text,
            "style": r.style,
            "hover": self.hover_lines(tile),
            "dialogue": sim.dialogue,
        }

    def handle_map_mouse(self, event):
        """
        Zooming and moving the map, Google Maps style: the wheel or the +/- buttons zoom,
        dragging with the left button moves the map. Returns "handled", ("click", pos) for
        a left click on the map that wasn't a drag (the caller decides what it does),
        or None if the event wasn't for the map.
        """
        r = self.renderer
        if event.type == pygame.MOUSEWHEEL:
            pos = pygame.mouse.get_pos()
            if r.map_area.collidepoint(pos) and event.y:
                r.zoom_by(WHEEL_ZOOM_STEP ** event.y, pos)
                return "handled"
            return None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            button = r.zoom_button_at(event.pos)
            if button is not None:
                r.zoom_by(BUTTON_ZOOM_STEP ** button)
                return "handled"
            if r.coords_button_at(event.pos):
                r.toggle_coords()
                return "handled"
            if r.view_rect.collidepoint(event.pos):
                self._press, self._panning, self._last_drag = event.pos, False, event.pos
                return "handled"
            return None
        if event.type == pygame.MOUSEMOTION and self._press is not None:
            if not self._panning:
                moved = abs(event.pos[0] - self._press[0]) + abs(event.pos[1] - self._press[1])
                self._panning = moved > DRAG_THRESHOLD
            if self._panning:
                r.pan_by(event.pos[0] - self._last_drag[0], event.pos[1] - self._last_drag[1])
                self._last_drag = event.pos
            return "handled"
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self._press is not None:
            press, dragged = self._press, self._panning
            self._press, self._panning = None, False
            return "handled" if dragged else ("click", press)
        return None

    def zoom_key(self, key):
        """+ / - keys zoom toward the middle of the view."""
        self.renderer.zoom_by(BUTTON_ZOOM_STEP if key in ZOOM_IN_KEYS else 1 / BUTTON_ZOOM_STEP)

    # --- Setup (mode "setup") ---

    def apply_map_size(self, force: bool = False):
        """
        Make a new map once the size or landscape chosen on the setup screen has stayed the
        same for MAP_SIZE_SETTLE seconds (so clicking through sizes doesn't make a map for each one).
        """
        if self._size_changed_at is None:
            return
        if not force and time.perf_counter() - self._size_changed_at < MAP_SIZE_SETTLE:
            return
        self._size_changed_at = None
        width, height = self.sim.requested_size
        landscape = dict(self.sim.requested_landscape)
        if ((width, height) == (self.sim.terrain.width, self.sim.terrain.height)
                and landscape == self.sim.landscape):
            return
        self.show_message(f"Making a {width} × {height} map…")
        person_type, elapsed = self.sim.person_type, self.sim.elapsed_minutes
        config = self.sim.config
        sim = Simulation(width, height, landscape=landscape, config=config)
        sim.requested_size = (width, height)
        sim.requested_landscape = landscape
        sim.weather = self.renderer.panel.weather
        sim.person_type, sim.elapsed_minutes = person_type, elapsed
        sim.setup_elapsed_hours = elapsed / 60.0
        sim.config.launch = None              # the old launch point may not suit the new map
        self._replace_sim(sim)
        self.renderer.probability_map = None
        self.renderer.p_max = None
        self.renderer.set_map_size(width, height)

    def show_message(self, text: str):
        """Put a short note over the map and show it now (before something slow, like making a map)."""
        r = self.renderer
        label = r.loading_font.render(text, True, (60, 64, 67))
        box = label.get_rect(center=r.map_area.center).inflate(round(32 * self.ui_scale), round(20 * self.ui_scale))
        pygame.draw.rect(self.screen, (255, 255, 255), box, border_radius=round(8 * self.ui_scale))
        self.screen.blit(label, label.get_rect(center=box.center))
        pygame.display.flip()

    def _sync_setup(self):
        """Copy the setup screen's choices (person type, time since last seen) to the simulation."""
        panel = self.renderer.panel
        self.sim.person_type = panel.selected_person_type
        self.sim.elapsed_minutes = panel.elapsed_minutes
        self.sim.setup_elapsed_hours = panel.elapsed_minutes / 60.0
        if tuple(panel.map_size) != tuple(self.sim.requested_size):
            self.sim.requested_size = tuple(panel.map_size)
            self._size_changed_at = time.perf_counter()
        self.sim.weather = panel.weather
        if panel.landscape != getattr(self.sim, "requested_landscape", None):
            self.sim.requested_landscape = dict(panel.landscape)
            self._size_changed_at = time.perf_counter()

    def handle_setup_events(self):
        """The setup screen: map choices on the left, drone settings on the right, click the last known position."""
        r = self.renderer
        for event in pygame.event.get():
            if self.handle_window_event(event):
                continue
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.MOUSEWHEEL:
                if r.panel.handle_setup_wheel(pygame.mouse.get_pos(), event.y):
                    self._sync_setup()
                elif not self.handle_operator_event(event):
                    self.handle_map_mouse(event)
                continue
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if r.panel.handle_setup_click(event.pos):
                    self._sync_setup()
                    continue
            if self.handle_operator_event(event):
                continue
            result = self.handle_map_mouse(event)
            if isinstance(result, tuple):         # a click on the map (not a drag)
                if r._pending is not None:         # map still loading: ignore the click
                    continue
                if self._size_changed_at is not None:
                    self.apply_map_size(force=True)   # the new size isn't made yet: make it, then click again
                    continue
                tile = r.screen_to_tile(result[1])
                if tile is None:
                    continue
                if r.operator is not None and r.operator.picking_launch:
                    self.use_tool(tile)               # where the drone launches from
                    continue
                self.start_mission(tile)
            elif event.type == pygame.KEYDOWN:
                if r.panel.handle_setup_key(event):   # arrows / Enter / Esc in the open menu
                    self._sync_setup()
                elif event.key in ZOOM_IN_KEYS or event.key in ZOOM_OUT_KEYS:
                    self.zoom_key(event.key)
                elif event.key == pygame.K_g:
                    r.toggle_coords()
                elif event.key == pygame.K_w:
                    r.panel.weather = next_weather(r.panel.weather)
                    self._sync_setup()
                elif event.key in (pygame.K_TAB, pygame.K_d) and len(self.manager.entries) > 1:
                    self.mode = "dashboard"
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
                    return

    def start_mission(self, lkp):
        """The last known position was picked: set the mission up and start searching."""
        r = self.renderer
        self.sim.post_lkp_setup(lkp, person_type=r.panel.selected_person_type,
                                elapsed_minutes=r.panel.elapsed_minutes)
        r.probability_map = self.sim.probability_map
        r.p_max = max(max(row) for row in self.sim.probability_map)
        if self.entry is not None:
            self.manager.set_paused(self.entry, False)
        else:
            self.sim.paused = False
        self.mode = "sim"

    def get_lkp(self):
        """Run the setup screen until the last known position is picked (kept for scripts and tests)."""
        self.mode = "setup"
        while self.running and self.mode == "setup":
            dt = min(self.clock.tick(FPS) / 1000, MAX_FRAME_DT)
            self.renderer.update(dt, pygame.mouse.get_pos())
            self.draw()
            self.handle_setup_events()
            self.apply_map_size()
            pygame.display.flip()

    # --- Dashboard (mode "dashboard") ---

    def handle_dashboard_event(self, event):
        action = self.dashboard.handle_event(event)
        if action is not None:
            self.dashboard_action(action)

    def dashboard_action(self, action):
        manager, board = self.manager, self.dashboard
        kind = action[0]
        entry = action[1] if len(action) > 1 and not isinstance(action[1], (str, int, type(None))) else None
        if kind == "back" and self.entry is not None:
            self._activate(self.entry)
        elif kind == "new":
            self._activate(manager.add(self._new_sim(), paused=True))
            board.message = ""
        elif kind == "run_all":
            for e in manager.entries:
                if e.sim.mission is not None and not e.finished:
                    manager.set_paused(e, False)
        elif kind == "remove_all":
            manager.remove_all()
            self.entry = self.sim = None
            board.selected = None
            board.fast_forward = False
            board.message = ""
        elif kind == "pause_all":
            for e in manager.entries:
                manager.set_paused(e, True)
            board.fast_forward = False
        elif kind == "fast":
            board.fast_forward = not board.fast_forward
            if board.fast_forward:
                board.message = "Fast-forwarding every running simulation to the end…"
        elif kind == "compare":
            board.compare = not board.compare
        elif kind == "export":
            path = os.path.join(export_dir(), time.strftime("comparison-%Y%m%d-%H%M%S.csv"))
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                manager.export_csv(path)
                board.message = f"Saved {path}"
                print(f"[dashboard] comparison saved to {path}")
            except OSError as error:
                board.message = f"Couldn't save the table: {error}"
        elif kind == "speed":
            for e in manager.entries:
                e.speed = action[1]
            board.message = f"Every simulation runs at {action[1]}× speed."
        elif kind == "style":
            manager.global_style = action[1]
            self.renderer.set_style(manager.style_for(self.entry))
        elif kind == "experiment":
            source = next((e for e in manager.entries if e.id == board.selected), None)
            if source is not None and source.sim.mission is not None:
                made = manager.experiment(source, action[1])
                board.message = (f"Made {len(made)} copies of “{source.name}” that differ only in "
                                 f"{action[1]}. Run all to compare them.")
        elif kind == "select":
            board.selected = entry.id
        elif kind == "open":
            self._activate(entry)
        elif kind == "toggle":
            manager.set_paused(entry, not entry.paused)
        elif kind == "reset":
            manager.reset(entry)
            if entry is self.entry:
                self.sim = entry.sim
        elif kind == "clone":
            new = manager.clone(entry)
            board.selected = new.id
        elif kind == "remove":
            manager.remove(entry)
            if entry is self.entry:
                if manager.entries:
                    self.entry = manager.entries[0]
                    self.sim = self.entry.sim
                else:
                    self.entry = self.sim = None
                    board.selected = None
                    board.fast_forward = False
                    board.message = ""

    # --- Main loop ---

    def draw(self):
        r = self.renderer
        if self.mode == "dashboard":
            self.dashboard.draw(self.screen, self.manager, self.entry, pygame.mouse.get_pos())
            return
        self.update_tool_preview()
        r.panel_info = self.panel_info()
        r.draw(self.sim, self.selecting, self.select_end, self.mode == "setup")

    def step_simulations(self, dt: float):
        """Advance every running simulation (the one on screen and the ones in the background)."""
        if self.dashboard.fast_forward:
            if self.manager.run_to_end():
                self.dashboard.fast_forward = False
                self.dashboard.message = "Every running simulation has finished."
        else:
            self.manager.step(dt)

    def main(self):
        while self.running:
            # dt is seconds since the last frame, so movement doesn't depend on frame rate.
            dt = min(self.clock.tick(FPS) / 1000, MAX_FRAME_DT)
            if self.mode == "setup":
                self.handle_setup_events()
                self.apply_map_size()
            else:
                self.handle_events()
            if not self.running:
                break
            frame_start = time.perf_counter()
            self.step_simulations(dt)
            self.renderer.update(dt, pygame.mouse.get_pos())
            self.renderer.fps = self.clock.get_fps()
            self.draw()
            pygame.display.flip()
            self.frame_times.append(time.perf_counter() - frame_start)
        self.report_fps()
        self.renderer.close()
        pygame.quit()

    def report_fps(self):
        """Print FPS stats when the game closes, to paste into PBI-10 (#55)."""
        work = sorted(self.frame_times[60:])   # skip the first second while things warm up
        if not work:
            return
        budget = 1 / FPS
        slow = sum(1 for t in work if t > budget)
        print(f"[perf] {len(work)} frames measured")
        print(f"[perf] work per frame: avg {sum(work) / len(work) * 1000:.1f} ms, "
              f"worst {work[-1] * 1000:.1f} ms (budget {budget * 1000:.1f} ms)")
        print(f"[perf] uncapped FPS estimate: {len(work) / sum(work):.0f}")
        print(f"[perf] frames over budget: {slow} ({slow / len(work):.1%})")


if __name__ == "__main__":
    Game().main()
