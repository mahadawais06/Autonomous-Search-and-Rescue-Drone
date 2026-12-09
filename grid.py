import numpy as np
import random

# 8-connected moves: 4 straight, then 4 diagonal.
DIRECTIONS = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]


class Grid:
    """
    2D occupancy grid map for rover navigation.

    Cells are represented as integers:
        0 = free
        1 = obstacle
    """

    def __init__(self, width: int = 20, height: int = 20, obstacle_ratio: float = 0.25):
        """
        Args:
            width: Number of columns.
            height: Number of rows.
            obstacle_ratio: Fraction of cells randomly set as obstacles (0.0-1.0).
        """
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=int)
        self._place_obstacles(obstacle_ratio)

    def _place_obstacles(self, ratio: float):
        """Randomly populate obstacles, ensuring start (0,0) and goal are always free."""
        for y in range(self.height):
            for x in range(self.width):
                if random.random() < ratio:
                    self.grid[y][x] = 1
        self.grid[0][0] = 0
        self.grid[self.height - 1][self.width - 1] = 0

    def is_free(self, x: int, y: int) -> bool:
        """Return True if (x, y) is within bounds and not an obstacle."""
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y][x] == 0

    def get_neighbors(self, x: int, y: int) -> list:
        """
        Return free 8-connected neighbors of (x, y). A diagonal neighbor only counts if both
        tiles beside the move are free too, so a path never clips the corner of an obstacle.
        """
        return [(x+dx, y+dy) for dx, dy in DIRECTIONS
                if self.is_free(x+dx, y+dy)
                and (dx == 0 or dy == 0 or (self.is_free(x+dx, y) and self.is_free(x, y+dy)))]

    def safe_step(self, a: tuple, b: tuple) -> bool:
        """True if one step from a to the neighbouring cell b is allowed (see get_neighbors)."""
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) != 1:
            return False
        return b in self.get_neighbors(*a)
