"""Team-facing, headless adapter. Coordinates are (x,y); cells: 0 free, 1 blocked."""
from grid import Grid
from rover import Rover
import numpy as np

class NavigationController:
    def __init__(self, cells, start=(0, 0), goal=None, sensor_radius=4):
        arr = np.asarray(cells, dtype=int)
        if arr.ndim != 2 or not all(v > 0 for v in arr.shape):
            raise ValueError('cells must be a nonempty 2D array')
        if not np.isin(arr, [0, 1]).all():
            raise ValueError('cells must contain only 0 (free) or 1 (obstacle)')
        height, width = arr.shape
        goal = goal if goal is not None else (width - 1, height - 1)
        for point in (start, goal):
            if len(point) != 2 or not (0 <= point[0] < width and 0 <= point[1] < height) or arr[point[1], point[0]] != 0:
                raise ValueError('start and goal must be free in-bounds cells')
        if not isinstance(sensor_radius, int) or sensor_radius < 0:
            raise ValueError('sensor_radius must be a nonnegative integer')
        self.grid = Grid(width, height, 0)
        self.grid.grid = arr.copy()
        self.rover = Rover(self.grid, tuple(start), tuple(goal), sensor_radius)
        self.state = 'ready'

    def start(self):
        if self.state in ('ready', 'paused'):
            self.state = 'running'
        return self.status()

    def pause(self):
        if self.state == 'running':
            self.state = 'paused'
        return self.status()

    def stop(self):
        if self.state not in ('success', 'unreachable', 'stuck'):
            self.state = 'stopped'
        return self.status()

    def tick(self):
        if self.state != 'running':
            return self.status()
        if self.rover.position == self.rover.goal:
            self.state = 'success'
        elif not self.rover.step():
            self.state = 'stuck'
        elif self.rover.position == self.rover.goal:
            self.state = 'success'
        return self.status()

    def run(self, max_steps=5000):
        if not isinstance(max_steps, int) or max_steps < 0:
            raise ValueError('max_steps must be a nonnegative integer')
        self.start()
        for _ in range(max_steps):
            if self.state != 'running':
                break
            self.tick()
        return self.status()

    def status(self):
        return {'state': self.state, 'position': self.rover.position,
                'goal': self.rover.goal, 'steps': len(self.rover.history),
                'replans': self.rover.replans, 'path': list(self.rover.path or [])}
