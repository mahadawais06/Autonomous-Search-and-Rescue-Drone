# Bear-Grylls-Bot

# Getting Started

Requires Python 3.9+ (tested on 3.9 and 3.12) on macOS, Windows or Linux.

```
pip install -r requirements.txt
python game.py          # interactive search-and-rescue simulation
python -m pytest        # run all tests (in tests/)
```

On macOS use `python3` (and `python3 -m pip`). Running the tests without opening windows:
`SDL_VIDEODRIVER=dummy python3 -m pytest`.

## macOS App

Install the requirements, then build the windowed macOS application from the
repository root:

```
python3 -m pip install -r requirements.txt
python3 -m PyInstaller --noconfirm --clean --windowed --name "Bear Grylls Bot" --osx-bundle-identifier com.beargrylls.bot --add-data "images:images" game.py
```

The app bundle is created at `dist/Bear Grylls Bot.app`. The `images/` folder is
bundled with the app, and `resources.py` resolves its path both in development
and in PyInstaller builds. The app isn't signed, so the first time macOS may say it
"can't be opened": right-click it and choose **Open**, or run
`xattr -dr com.apple.quarantine "dist/Bear Grylls Bot.app"` for a downloaded build.
Comparison tables exported from the built app go to `~/Documents/Bear Grylls Bot/`
(from source: `experiments/` in the project).

## Using It

1. **Setup.** Choose the person type, time since last seen, map size, landscape and weather on the
   left; battery, ceiling (highest the drone may fly), launch point and search strategy on the right.
   **Pick** then a map click sets the launch point (it must be a free tile); otherwise the drone
   launches at the last known position. Click the map to set the last known position: the search starts.
2. **Guide the search** with the map tools on the right panel. The drone isn't ordered around: it
   re-weighs the probability map and replans (the panel's *Drone thinking* log says why).
3. **Dashboard** (Tab, or the Dashboard button): every simulation as a card. Clone one, or run an
   experiment preset (strategies, ceilings, batteries, with/without guidance) to get identical
   searches that differ in one setting; Run all, Fast-forward, then **Table** to compare them and
   **Export CSV**.

**Controls (game.py):**

| Input | Action |
|-------|--------|
| Left click | Use the map tool: **Boost** (likelier), **Set %** (exact probability per tile), **Exclude** (rule out), **Fly to** (send the drone) |
| Shift-drag, right-drag (Mac: Ctrl- or Cmd-drag) | Use the map tool on a box (Fly to: search the box) |
| Alt/Option-click | Boost: make less likely. Exclude: put the area back |
| B / V / E / F, [ ] | Pick Boost / Set % / Exclude / Fly to; brush size |
| Left drag, wheel, + / − | Move and zoom the map |
| Tab or D | Dashboard of all simulations |
| P | Clear queued fly-to targets |
| X | Abort the current mission |
| W | Next weather |
| 1 – 6 | Toggle map layers: elevation colors, contour lines, target backlog, searched area, probability, planned A* route (or click them in the sidebar) |
| Space | New map and mission |
| Esc | Quit |

The window can be resized or maximized; the map is repainted in more detail at larger sizes.

## How the Drone Searches

- **Obstacles.** A tile is an obstacle if the drone can't fly over it below its ceiling: mountain
  peaks always (at the default 400 m ceiling, exactly the peaks), and with a lower ceiling also high
  ground and tall vegetation (ground + vegetation height + clearance above the ceiling). Routes never
  enter an obstacle or cut its corner; every step is checked again before the drone takes it.
- **Vegetation.** Grassland, brush (1–3 m), deciduous forest (8–25 m) and conifers (20–45 m) differ
  in how they look, how tall they are, and how much they hide a person from the camera.
- **Probability.** A Bayesian map: prior (terrain, person type, distance) × operator guidance ×
  what's been searched. Every look multiplies a tile by (1 − chance the camera would have spotted the
  person there), so dense canopy is cleared slowly and open ground quickly.
- **Under the canopy.** Where the goal is in woods tall enough to fly under, the crowns hide the
  ground from above, and enough probability is at stake, the drone drops through a nearby clearing,
  flies slowly between the trunks (it can see the forest floor, but only 3 tiles ahead) and climbs
  back out through a clearing. It never passes through the crowns or under trees too short to fly
  beneath. On the map it is drawn smaller as it descends, then seen through the leaves with a faint
  ring around it. (The *Under trees* experiment compares searches with and without this.)
- **Drone size.** The drone is drawn bigger the higher it flies and smaller as it comes down.
- **Replanning.** The drone re-picks its goal when the operator changes the map, the ceiling changes,
  its goal turns out to be already searched or excluded, a much better goal appears, or the battery
  can't reach the goal and still get home.

## Code Layout

| File | Component | Purpose |
|------|-----------|---------|
| `game.py` | Interface | Pygame window and main loop: setup screen, search view and dashboard; input, then simulation updates, then draw |
| `renderer.py` | Display | All pygame drawing of the map: cached satellite picture, view styles, probability/obstacle/excluded overlays, route, drone |
| `operator_panel.py` | Interface | Right panel: battery, ceiling, launch point, strategy, view style, map tools, the drone's dialogue |
| `dashboard.py` | Interface | Cards for every simulation, run/pause/clone/experiment controls, comparison table |
| `minimap.py` | Display | Small numpy pictures of a simulation in each view style (terrain, heatmap, obstacles, tactical) |
| `satellite.py` | Display | Procedural satellite-style map picture: terrain colors, tree crowns, texture, hillshading, contour lines |
| `sidebar.py` | Interface | Left panel: mission status, Pause / Reset / Show hidden buttons, map layer switches |
| `simulation.py` | Navigation | Headless simulation: drone movement, mission flow, guidance, replanning, metrics |
| `sim_manager.py` | Navigation | Several isolated simulations: create, clone, experiments, run, compare, CSV export |
| `sim_config.py` | Navigation | Drone settings (`SimConfig`) and reproducible scenarios (`Scenario`) |
| `belief.py` | Navigation | Bayesian probability map: observations, boost / set / exclude |
| `strategies.py` | Navigation | Search strategies: probability-greedy, sweep (lawnmower), spiral |
| `dialogue.py` | Navigation | The drone's timestamped internal dialogue |
| `world.py` | Environment | Random terrain, elevation, vegetation, obstacles for a ceiling, and the navigation grid |
| `mission.py` | Navigation | Search logic: what the camera sees, detections, belief updates |
| `target_identifier.py` | Navigation | Drone field of view, visibility through vegetation/mountains, object placement |
| `rover.py` | Navigation | Optimistic A* rover; `update(dt)` drives it in real time at `speed` tiles/second |
| `astar.py`, `frontier.py`, `grid.py`, `sensor.py` | Navigation | Pathfinding, frontier exploration, occupancy grid, simulated lidar |
| `integration.py` | Integration | Headless adapter for teammates (see `docs/INTEGRATION_GUIDE.md`) |
| `config.py` | | Shared settings: map size, drone speed, window size |
| `tests/` | Testing | Automated tests, one file per component (`python -m pytest`) |
| `docs/` | Documentation | Supporting guides |
| `images/` | Display | Tile, drone, and background images |

Only `game.py`, `renderer.py`, `operator_panel.py`, `dashboard.py` and `sidebar.py` use pygame; the
simulation runs headless, so it can be tested (and run many times over for experiments) without a window.

# Project Goal 
The main goal for our project is to create a system that accurately simulates a rescue drone operation in a realistic virtual environment while including user input options. The system will be composed of multiple components, and each are integrated in a way that allows for each component to be developed independent of other components. The core component is the **Environment Component**, which generates and holds the virtual environment and is responsible for obstacle generation as well. To simulate the drone the **Navigation Component** holds all drone data, and handles autonomous navigation and obstacle avoidance and target detection. The **Display Component** will display the virtual environment and the drone as well as its objectives in real time in a manner that is accessible and easily understandable for users. This will complement the **Interface Component** which presents the user with input options such as area targeting.


# User Story 
As a search-and-rescue drone operator, I need to have a drone that can autonomously search for a person as well as accept user input so that I am able to rescue more missing people.


# Primary Users 
Search and Rescue drone operator, Product Owner, Software Licensing team of Search and Rescue department, Leader responsible for training operators to use the software

# User Scenario 
As a search-and-rescue drone operator, I use the simulated drone software system to locate a missing person in a virtual environment that simulates a real-world search area. My primary goal is to find the missing person as efficiently and safely as possible while maintaining control over the drone’s flight parameters. I interact with the system through a user interface that accepts varied operator inputs, such as target locations and points of interest. Based on these inputs, the system initializes the simulation and prepares the drone to begin its autonomous search.

Once the simulation starts, I monitor the drone as it navigates the environment and searches for the missing person without requiring constant manual control. Throughout the mission, the system tracks and displays the drone’s current speed and altitude, allowing me to verify that it is operating within the desired flight parameters. If I need to change the target area or adjust the drone’s speed or height, I provide new instructions through the interface, and the system responds by updating the drone’s behavior. When the simulated drone detects the missing person, the system alerts me and provides the relevant location information so I can assess the result. By the end of the simulation, I expect to have successfully located the missing person.

# Functional Requirements
FR-01
The system shall provide a simulated search and rescue environment that have a defined search area, obstacles, and a missing person target.

FR-02
The system  allows  drone operators to start, pause, resume, and stop the search mission.

FR-03
The system will autonomously navigate through the simulated search area without requiring continuous manual control.

FR-04
The system detects obstacles within the simulated environment and adjust its route according to it  to avoid collisions.

FR-05
The system shall identify a missing person target when the target satisfies the simulation's detection conditions and requirements.

FR-06
The system also allows the operator to provide search parameters, including the starting location and search area.

FR-07
The system shall display the drone's current position and search progress during a mission.

FR-08
The system shall notify the operator when a missing-person target is detected and report its location.

FR-09
The system shall calculate a navigation path to cover the designated search area.

FR-10
The system shall record mission results, including areas searched, targets detected, and mission completion status.

FR-11
The system shall allow the operator to restart a simulation or begin a new search mission.

FR-12
The system shall terminate the mission when the search is completed or the operator issues a stop command



# Nonfunctional Requirements

NFR-01  Performance
The simulation shall initialize within 5 seconds under the agreed testing environment.

NFR-02  Response Time
The system shall process operator commands within 1 second during normal operation.

NFR-03  Reliability
The system shall complete at least 95% of predefined test missions without an unexpected software failure.

NFR-04  Accuracy
The target detection component shall correctly identify at least 90% of detectable targets across the agreed test scenarios.

NFR-05  Usability
A new operator shall be able to start a basic search mission within 3 minutes using the provided instructions.

NFR-06 Maintainability
The software shall separate navigation, obstacle detection, target detection, and user interaction into independently testable components.

NFR-07 Compatibility
The application shall run successfully in the team's documented development environment.

NFR-08 Safety
The simulated drone shall avoid collisions in at least 95% of the team's predefined obstacle-avoidance tests.

NFR-09 Testability
Each major functional component shall have documented test cases covering expected behavior and at least one failure condition.

NFR-10 Documentation
The GitHub repository shall contain setup instructions, execution instructions, dependencies, and a description of the main system components.

# Definition of Done
Our team’s shared definition of done defines a finished software increment as one that can be demonstrated in the context of the fully integrated system (be runnable without bugs within the entire program), has specific tests and is able to pass them, and is integrated into the shared GitHub repository. We will make sure that future software increments follow these guidelines so we have a standard for our progress.


## Team Members
- Jason Chen
- Mahad Awais
- Aung Aung Myint Myat
- Andrew Gustafson
- Connor Powers
- Abdul Wahid Khan  
- Muhammad Ali Badar Bajwa