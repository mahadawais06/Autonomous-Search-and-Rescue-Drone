class LidarSensor:
    """
    Simulated 2D LIDAR sensor with a circular field of view.

    Uses Manhattan distance to define the sensor footprint,
    approximating a diamond-shaped scan pattern.
    """

    def __init__(self, radius: int = 4):
        """
        Args:
            radius: Maximum sensing range in grid steps (Manhattan distance).
        """
        self.radius = radius

    def scan(self, grid, rover_x: int, rover_y: int) -> dict:
        """
        Observe all cells within sensor range.

        Args:
            grid: Ground-truth Grid object.
            rover_x: Current rover x position.
            rover_y: Current rover y position.

        Returns:
            Dict mapping (x, y) -> cell value (0 = free, 1 = obstacle).
        """
        # Only the rows and columns that are both in range and on the map: with a long range
        # (the drone's covers the whole map) checking every spot in range would take ages.
        observations = {}
        r = self.radius
        for ny in range(max(0, rover_y - r), min(grid.height, rover_y + r + 1)):
            span = r - abs(ny - rover_y)              # how far sideways the diamond reaches on this row
            row = grid.grid[ny]
            for nx in range(max(0, rover_x - span), min(grid.width, rover_x + span + 1)):
                observations[(nx, ny)] = row[nx]
        return observations
