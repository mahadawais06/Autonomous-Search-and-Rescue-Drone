# CS 361 rover integration guide

`integration.py` is an optional headless adapter for the Bear Grylls Bot team. The pygame game uses `simulation.py` directly instead.

## Data contract

- `cells`: rectangular 2D array, `cells[y][x]`; 0 = free, 1 = obstacle.
- `start`, `goal`, and `status()['position']`: `(x, y)` tuples, zero-based.
- `status()` returns `state`, `position`, `goal`, `steps`, `replans`, `path`.
- `start()`, `pause()`, `stop()`, `tick()`, `run(max_steps)` are callable from an operator UI or simulation loop.
- `run()` is bounded by `max_steps`; state may remain `running` when the budget is exhausted.
- An unreachable goal returns `stuck` in this adapter; it does not expose `Rover.run()`'s ground-truth `unreachable` precheck.

## Example

```python
from integration import NavigationController
cells = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
nav = NavigationController(cells, start=(0, 0), goal=(2, 2))
nav.start()
while nav.status()['state'] == 'running':
    update = nav.tick()
    print(update['position'], update['state'])
```

`tick()` moves one cell per call. For movement in real time, call `Rover.update(dt)` instead; it moves `speed` cells per second and returns the cells entered.

## Running tests

`python -m pytest`

## Limitations / integration TODO

- `LidarSensor` reads a full ground-truth occupancy map, so external live sensor observations are not yet supported.
- `Rover.run()` performs a ground-truth reachability check. The adapter uses `step()` instead.
- `tick()` does not provide live replanning from changing environment data.
- `stop()` is terminal; construct a new controller to restart.
- A* is 8-connected (diagonal moves cost the same as straight ones); no robot footprint or physical dynamics.
