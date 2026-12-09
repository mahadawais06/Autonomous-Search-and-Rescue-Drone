import heapq
import math


DIAGONAL_COST = math.sqrt(2)   # a diagonal step is this much longer than a straight one


def heuristic(a: tuple, b: tuple) -> float:
    """
    Octile distance between two grid cells: the length of the shortest 8-connected
    path on open ground, with diagonal steps costing DIAGONAL_COST. It never
    overestimates, so A* paths stay shortest.
    """
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dx, dy) + (DIAGONAL_COST - 1) * min(dx, dy)


def astar(grid, start: tuple, goal: tuple) -> tuple:
    """
    A* pathfinding on a grid.

    Args:
        grid: Object with a get_neighbors(x, y) method.
        start: (x, y) start cell.
        goal:  (x, y) goal cell.

    Returns:
        path: List of (x, y) from start to goal, or None if unreachable.
        explored: List of visited nodes in order (useful for visualization).
    """
    # Ties in f are broken toward the node nearer the goal (smaller h), so of several equally
    # short routes the planner takes the straightest one (diagonals first, no staircases).
    open_set = []
    heapq.heappush(open_set, (0, 0, start))

    came_from = {}
    g_score = {start: 0}
    explored = []
    visited = set()

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current in visited:
            continue
        visited.add(current)
        explored.append(current)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path, explored

        for neighbor in grid.get_neighbors(*current):
            diagonal = neighbor[0] != current[0] and neighbor[1] != current[1]
            tentative_g = g_score[current] + (DIAGONAL_COST if diagonal else 1)
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                h = heuristic(neighbor, goal)
                heapq.heappush(open_set, (tentative_g + h, h, neighbor))

    return None, explored
