"""Shared settings for the simulation and the pygame front end."""

# --- Map ---
MAP_WIDTH = 50    # tiles
MAP_HEIGHT = 40  # tiles

# --- Drone ---
DRONE_SPEED = 3.0           # tiles per second, cruising
DRONE_ACCELERATION = 3.0    # tiles per second per second, speeding up and braking
EQUAL_SPEED_ALL_DIRECTIONS = True   # diagonal steps take sqrt(2) as long, so speed looks the same every way
DRONE_SENSOR_RADIUS = 100   # lidar range used for path planning (covers the whole map)
MAX_FRAME_DT = 0.25         # clamp long frames (e.g. window drag) so the drone never teleports
TURN_SPEED = 720.0          # fastest the drone turns, degrees per second (a 180 turn takes ~0.3 s)
TURN_SMOOTHING = 0.06       # seconds; turns ease into their final angle instead of stopping dead
LOOK_AHEAD = 1.2            # tiles along the route the drone faces, so it turns into corners early
REST_TIME = 0.15            # seconds hovering before the drone counts as stopped (starts its next flight from 0)

# --- Terrain ---
NATURAL_TERRAIN = True      # mountain ranges, rivers, valleys, fields and trails (False: the old random hills and lakes)
TREE_HEIGHT = (8, 40)       # metres: shortest and tallest trees (the drone flies over the treetops)

# --- Battery ---
BATTERY_CAPACITY = 240.0    # seconds the drone can hover on a full charge (flying uses it faster)
MOVE_DRAIN = 0.25           # flying at cruise speed uses 25% more charge than hovering
CLIMB_DRAIN = 0.01          # extra seconds of charge per metre climbed (descending is free)
RETURN_RESERVE = 0.05       # head home in time to land with at least 5% left
RETURN_MARGIN = 1.15        # budget 15% extra for the trip home (braking, slightly longer routes)
LOW_BATTERY = 25            # percent: shown as a warning in the sidebar

# --- Altitude ---
METRES_PER_ELEVATION = 10   # one elevation unit is 10 m; lake level is 0 m
CRUISE_HEIGHT = 60          # metres the drone flies above the highest ground nearby
LOOKAHEAD_TILES = 2         # the drone clears the highest ground this many tiles around it
ALTITUDE_SMOOTHING = 0.4    # seconds the drone takes to settle at a new height
MIN_CLEARANCE = 20          # metres; safety floor, the drone never gets closer to the ground or treetops
DRONE_MAX_ALTITUDE = 400    # metres; the drone can't fly higher, so it goes around taller mountains

# --- Flying under the canopy (see Simulation: searching between the trunks) ---
UNDER_CANOPY_HEIGHT = 3.0   # metres above the ground the drone flies at under the trees
LOW_CLEARANCE = 2.0         # metres; flying low it never gets closer than this to the ground or brush
CROWN_BASE_SHARE = 0.45     # a tree's lowest branches start at this share of its height
CROWN_MARGIN = 1.5          # metres kept below the lowest branches
UNDER_CANOPY_SPEED = 0.4    # share of cruising speed under the trees (weaving between trunks)
VERTICAL_SPEED = 12.0       # metres per second, dropping into or climbing out of a clearing

# --- Window ---
SCREEN_WIDTH = 1050         # Tile area is a square, sidebar takes up 250 px on the left side
SCREEN_HEIGHT = 800
SIDEBAR_WIDTH = 250
FPS = 60
WINDOW_TITLE = "Bear Grylls Bot"

# --- Tile-wiggle ---
MAX_ELEVATION = 70
MIN_ELEVATION = -40
