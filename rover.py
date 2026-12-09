from grid import Grid, DIRECTIONS
from sensor import LidarSensor
from astar import astar
from frontier import nearest_frontier, UNKNOWN
import math
import numpy as np

# Rover states
MOVING = 'moving'
SUCCESS = 'success'
STUCK = 'stuck'

CREEP_SPEED = 0.3   # tiles per second: slowest speed while braking, so the rover always arrives


class OptimisticGrid:
    """Wrapper that treats UNKNOWN cells as free for optimistic planning."""

    def __init__(self, known_map):
        self.km = known_map
        self.width = known_map.width
        self.height = known_map.height
        self.grid = known_map.grid  # for visualizer compatibility

    def _passable(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and self.km.grid[y][x] != 1

    def get_neighbors(self, x, y):
        result = []
        for dx, dy in DIRECTIONS:
            nx, ny = x+dx, y+dy
            if self._passable(nx, ny):  # free or unknown = passable
                if dx and dy and not (self._passable(nx, y) and self._passable(x, ny)):
                    continue            # never clip the corner of a known obstacle
                result.append((nx, ny))
        return result


class Rover:
    """
    Autonomous rover using Optimistic A*:
    - Unknown cells assumed free (optimistic)
    - Replans only when obstacle found on current path
    - Falls back to frontier exploration if goal appears unreachable

    Can be driven two ways:
    - run(): plan and drive the whole route at once (headless / replay)
    - update(dt): drive in real time, at up to `speed` cells per second
    """

    def __init__(self, grid: Grid, start: tuple, goal: tuple, sensor_radius: int = 4,
                 speed: float = 3.0, max_steps: int = 5000, diagonal_cost: float = 1.0,
                 acceleration: float = None, start_speed: float = 0.0, brake_at_goal: bool = True):
        """
        diagonal_cost: how many straight steps' worth of time a diagonal step takes.
            1.0 (default) treats diagonals like straight steps; sqrt(2) makes the
            rover move at the same real speed in every direction.
        acceleration: tiles per second per second for speeding up and braking.
            None (default) means the rover is at full speed instantly.
        start_speed: speed already reached when this route starts (e.g. from the last one).
        brake_at_goal: slow down so the rover comes to rest exactly at the goal.
        """
        self.ground_truth = grid
        self.start = start
        self.goal = goal
        self.position = start
        self.sensor = LidarSensor(radius=sensor_radius)
        self.speed = speed
        self.max_steps = max_steps
        self.diagonal_cost = diagonal_cost
        self.acceleration = acceleration
        self.brake_at_goal = brake_at_goal
        self.velocity = speed if acceleration is None else min(start_speed, speed)

        self.known_map = Grid(grid.width, grid.height, obstacle_ratio=0.0)
        self.known_map.grid = np.full((grid.height, grid.width), UNKNOWN, dtype=int)

        self.path = []
        self.history = []
        self.scan_history = []
        self.replans = 0
        self.blocked_steps = 0   # times a step was refused because it would enter an obstacle
        self.mode_history = []
        self.current_target = None

        self.state = SUCCESS if start == goal else MOVING
        self._step_timer = 0.0

    def is_goal_reachable(self) -> bool:
        """Check against the ground truth whether the goal can be reached at all."""
        path, _ = astar(self.ground_truth, self.position, self.goal)
        return path is not None

    def _obstacle_on_path(self):
        """Check if any known obstacle appeared on the upcoming path."""
        for (x, y) in self.path[1:self.sensor.radius + 2]:
            if self.known_map.grid[y][x] == 1:
                return True
        return False

    def _plan_optimistic(self, target):
        """Plan to target treating unknowns as free."""
        og = OptimisticGrid(self.known_map)
        path, _ = astar(og, self.position, target)
        return path

    def _replan(self):
        # Primary: optimistic path to goal
        path = self._plan_optimistic(self.goal)
        if path:
            self.current_target = self.goal
            self.mode_history.append('goal')
            return path

        # Fallback: frontier exploration
        f = nearest_frontier(self.known_map, self.position)
        if f:
            path = self._plan_optimistic(f)
            if path:
                self.current_target = f
                self.mode_history.append('frontier')
                return path

        self.mode_history.append('stuck')
        return None

    def _sense(self) -> bool:
        """Scan from the current cell and update the known map. Returns True if it changed."""
        obs = self.sensor.scan(self.ground_truth, *self.position)
        self.scan_history.append((self.position, obs))

        map_changed = False
        for (x, y), val in obs.items():
            if self.known_map.grid[y][x] != val:
                self.known_map.grid[y][x] = val
                map_changed = True
        return map_changed

    def plan_ahead(self):
        """
        Scan and plan before the first move, so the next cell is known while
        the drone is still flying toward it. Does nothing once a path exists.
        """
        if self.state != MOVING or self.path:
            return
        self._sense()
        self.path = self._replan()
        self.replans += 1

    @property
    def next_cell(self):
        """The cell the rover is currently flying toward, or None."""
        if self.state == MOVING and self.path and len(self.path) >= 2:
            return self.path[1]
        return None

    def _step_cost(self) -> float:
        """Time cost of the next step, in straight steps: diagonal_cost for diagonals."""
        nxt = self.next_cell
        if nxt is not None and nxt[0] != self.position[0] and nxt[1] != self.position[1]:
            return self.diagonal_cost
        return 1.0

    def remaining_distance(self) -> float:
        """Distance left along the planned path, in straight steps (a diagonal counts diagonal_cost)."""
        total = 0.0
        for (x0, y0), (x1, y1) in zip(self.path, self.path[1:]):
            total += self.diagonal_cost if x0 != x1 and y0 != y1 else 1.0
        return max(total - self._step_timer, 0.0)

    def _change_speed(self, dt: float):
        """
        Speed up toward full speed at `acceleration`, and brake in time to stop
        at the goal: the fastest speed that can still stop in the distance left
        is sqrt(2 * acceleration * distance).
        """
        if self.acceleration is None:
            self.velocity = self.speed
            return
        target = self.speed
        if self.brake_at_goal:
            stopping = math.sqrt(2 * self.acceleration * self.remaining_distance())
            target = min(target, max(stopping, CREEP_SPEED))
        self.velocity = min(self.velocity + self.acceleration * dt, target)

    @property
    def step_progress(self) -> float:
        """How far (0 to 1) the rover is through its current step."""
        if self.next_cell is None:
            return 0.0
        return min(self._step_timer / self._step_cost(), 1.0)

    def step(self):
        """Scan, replan if needed, and move one cell. Returns False if no move was made."""
        if self.position == self.goal:
            return False

        map_changed = self._sense()

        needs_replan = (
            not self.path
            or self.position == self.current_target
            or (map_changed and self._obstacle_on_path())
        )

        if needs_replan:
            self.path = self._replan()
            self.replans += 1
        else:
            self.mode_history.append('goal' if self.current_target == self.goal else 'frontier')

        if not self.path or len(self.path) < 2:
            return False

        # Hard constraint: never enter an obstacle or clip its corner, whatever the plan says
        # (the map may have changed since it was made). Check the real map, replan once.
        if not self.ground_truth.safe_step(self.position, self.path[1]):
            self._sense()
            self.path = self._replan()
            self.replans += 1
            self.blocked_steps += 1
            if (not self.path or len(self.path) < 2
                    or not self.ground_truth.safe_step(self.position, self.path[1])):
                self.path = []
                return False

        self.history.append(self.position)
        self.position = self.path[1]
        self.path = self.path[1:]
        return True

    def _advance(self):
        """Take one step and update the rover's state."""
        moved = self.step()
        if self.position == self.goal:
            self.state = SUCCESS
        elif not moved or len(self.history) >= self.max_steps:
            self.state = STUCK
        return moved

    def update(self, dt: float) -> list:
        """
        Drive the rover in real time.

        Args:
            dt: Seconds since the last update.

        Returns:
            The cells entered during this update, in order (usually zero or one).
        """
        entered = []
        if self.state != MOVING:
            return entered

        self.plan_ahead()
        self._change_speed(dt)
        self._step_timer += dt * self.velocity
        while self.state == MOVING:
            cost = self._step_cost()
            if self._step_timer < cost:
                break
            self._step_timer -= cost
            if self._advance():
                entered.append(self.position)
        return entered

    def run(self, max_steps=None):
        """Drive the whole route at once. Returns 'success', 'unreachable', or 'stuck'."""
        if max_steps is not None:
            self.max_steps = max_steps
        if not self.is_goal_reachable():
            return 'unreachable'
        while self.state == MOVING:
            self._advance()
        return self.state
