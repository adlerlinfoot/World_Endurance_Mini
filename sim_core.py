"""Fixed-step, deterministic multi-class traffic model for Circuit de la Sarthe.

Positions are car reference points in metres. Internally, distance is unwrapped
for ordering and timing. All traffic rules use modular distance on the circuit.
"""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from math import inf, isfinite, radians, sqrt, tan
import os

import numpy as np

TRACK_LENGTH = 13_626.0
DT = 0.05
CAR_LENGTH = 4.65
CAR_WIDTH = 2.1
TRACK_WIDTH = 10.0
MAX_BALLAST_KG = 45.0
BALLAST_STEP_KG = 10.0
MANUFACTURER_BALLAST_KG = {
    "Toyota": 30.0, "BMW": 20.0, "Ferrari": 15.0, "Cadillac": 10.0, "Alpine": 5.0,
}
MIN_HEADWAY = 12.4
CRASH_LENGTH = 11.8
CRASH_WIDTH = 0.84  # lateral lane units
LATERAL_OVERLAP = 0.72
PASS_CLEARANCE = 0.75
PASS_RANGE = 42.0
PASS_MIN_GAP = 8.0
PASS_CLOSING_MARGIN = 0.4
PASS_MAX_CURVATURE = 0.0025
SELECTIVE_LIFT_THROTTLE = 0.65
PASS_DRAG_MULT = 0.988
PASS_TOW_DECAY = np.exp(-DT / 1.7)
PASS_REAR_CLEARANCE = 9.0
PASS_FORWARD_CLEARANCE = 14.0
PASS_FINISH_CLEARANCE = 13.0
PASS_OFFSETS = np.array([-0.85, 0.85])
ON_TRACK_LIMIT = 1.15
LANE_WIDTH = TRACK_WIDTH / (2 * ON_TRACK_LIMIT)
LANE_LIMIT = 2.0
MAX_LAT_RATE = 2.2
WAKE_LATERAL_RANGE = 1.0
DIRTY_AIR_GRIP = 0.92
LOOKAHEAD = 175.0
BRAKING_EFFICIENCY = 0.92
WAKE_LENGTH = 45.0
GRID_ROW_SPACING = 14.0
GRID_SPEED = 33.3
GRID_CLASS_GAP = 120.0
MAX_HYPERCARS = 32
MAX_GT3 = 62
GRID_LANE_HOLD = 85.0  # metres past start/finish before changing lanes
TRACTION_SCRUB = 0.82
PIT_ENTRY = 13280.0
PIT_SPEED_LINE = 13550.0
PIT_EXIT = 420.0
PIT_EXIT_HOLD = 60.0  # Stay on the inside edge after rejoining.
# Positive lateral offsets put the pit facilities inside the clockwise circuit.
PIT_X = 1.6
PIT_BOX_X = 2.0
PIT_MERGE_X = ON_TRACK_LIMIT
PIT_LIMIT = 16.67
PIT_STALLS = (*range(40, 361, 10), *range(45, 360, 10), *(42.5 + 5 * i for i in range(64)))
FUEL_SERVICE_SECONDS = 28.0
TIRE_SERVICE_SECONDS = 10.5
AMBIENT_TEMP = 24.0
GRID_TIRE_TEMP = 88.0
FRESH_TIRE_TEMP = 45.0
SOFT_PEAK_GRIP = 1.035
WEAR_PER_LAP = 0.048
TIRE_HEAT = 2.8e-4
TIRE_COOL = 5.5e-7
TIRE_SCRUB = 0.004
TRAFFIC_ALPHA = -np.expm1(-DT / 45.0)
MECHANICAL_RATE = 0.15 / 3600  # per car per simulation second
IMPACT_COOLDOWN = 8.0
REJOIN_GHOST_SECONDS = 4.0
REACTION_ERROR_RATE = 0.12  # per second in a close, closing approach
FCY_SPEED = 80 / 3.6
FCY_COOLDOWN = 45.0
STRANDED_SPIN_SECONDS = 2.0
WRECK_SPEED = 15.0
WRECK_LIMIT = 30.0
WRECK_UPSTREAM = 450.0
WRECK_DOWNSTREAM = 50.0
WRECK_CLEAR_SECONDS = 8.0
STATIONARY_DESPAWN_TICKS = round(60.0 / DT)
SUSPENSION_SECONDS = 18.0
SPIN_SECONDS = 3.5
SPIN_SPEED = 12.0
SPIN_RUNOFF_X = 1.75
OPENING_SECONDS = 25.0
LARGE_GRID_SIZE = 54
SIDE_NUDGE = 0.12
OPENING_NUDGE = 0.15
SIDE_NUDGE_SECONDS = 0.30
SIDE_NUDGE_RATE = 0.6
REJOIN_SPEED = 20.0 / 3.6
REJOIN_ACCEL = 0.8
REJOIN_STEER_RATE = 0.9
REJOIN_LATERAL_DECEL = 0.9  # lateral units per second squared
REJOIN_HEADING_SLOPE = tan(radians(17.5))
REJOIN_ALIGNED_SLOPE = tan(radians(3.0))
REJOIN_EDGE = 1.0
REJOIN_CLEARANCE = MIN_HEADWAY + 4.0
REJOIN_EDGE_HOLD = 25.0
REVERSE_SPEED = 2.5
REVERSE_ACCEL = 2.0
REVERSE_DISTANCE = 20.0
REPAIR_SECONDS = 22.0
PUNCTURE_SPEED = 44.4
INCIDENT_FIELDS = {
    "pace_mode": 0, "stretch_until": -inf, "problem": 0, "problem_until": -inf,
    "fade_at": inf, "runoff_until": -inf, "runoff_x": 0.0, "spin_until": -inf,
    "no_collision_until": -inf, "rejoin_pending": False, "rejoin_merging": False, "rejoin_hold_to": -inf,
    "reverse_left": 0.0, "reverse_speed": 0.0, "reverse_used": False,
    "stranded_since": -inf, "spin_fcy_reported": False, "pileup": False, "marshal_clearing": False,
    "stopped_since": -inf, "stationary_ticks": 0, "despawned": False, "despawn_pit_phase": 0,
    "selective_hold_to": -inf,
    "rub_until": -inf, "rub_x": 0.0, "reaction_until": -inf, "aero": 1.0, "damage_grip": 1.0, "repair": False,
    "retired": False, "is_gt3": False,
}


class PitPhase(IntEnum):
    RACE = 0
    ENTRY = 1
    TO_BOX = 2
    SERVICE = 3
    WAIT = 4
    EXIT = 5
    MERGE = 6


class PaceMode(IntEnum):
    STANDARD = 0
    PUSH = 1
    SAVE = 2


class Problem(IntEnum):
    NONE = 0
    PUNCTURE = 1
    HYBRID_RESET = 2
    BRAKE_FADE = 3
    TERMINAL_DNF = 4


PACE_POWER = np.array([1.0, 1.015, 0.988])
PACE_GRIP = np.array([1.0, 1.015, 1.0])
PACE_CONSUMPTION = np.array([1.0, 1.22, 0.82])


def lateral_overlap(x, next_x=None, width=LATERAL_OVERLAP):
    """Pairs with overlapping bodies now or at any point in a steering step."""
    start = x[:, None] - x[None, :]
    if next_x is None:
        return np.abs(start) < width
    end = next_x[:, None] - next_x[None, :]
    return (np.minimum(start, end) < width) & (np.maximum(start, end) > -width)


@dataclass(frozen=True, slots=True)
class Segment:
    start: int
    end: int
    name: str
    radius: float = inf
    direction: int = 0
    line: tuple[tuple[float, float], ...] = ()

    @property
    def kind(self) -> str:
        return "STRAIGHT" if self.radius == inf else "CORNER"


RIGHT = 1
LEFT = -1
# Distances are measured along the displayed centerline and normalized to the
# 13,626 m race distance. This keeps geographic bends at their braking markers.
SEGMENTS = (
    Segment(0, 825, "Main Pit Straight & Dunlop Approach"),
    Segment(825, 1005, "Dunlop Chicane", 75, LEFT,
            ((0, 0.6), (0.37, -0.75), (0.64, 0.75), (1, 0.45))),
    Segment(1005, 1699, "Dunlop Esses", 155, RIGHT,
            ((0, 0.45), (0.16, -0.45), (0.42, 0.75), (0.72, -0.65), (1, -1))),
    Segment(1699, 2084, "Tertre Rouge", 195, RIGHT,
            ((0, -1), (0.64, 0.9), (1, -0.65))),
    Segment(2084, 4030, "Mulsanne Straight Part 1"),
    Segment(4030, 4275, "Forza / First Mulsanne Chicane", 88, LEFT,
            ((0, -0.7), (0.15, 0.65), (0.5, -0.85), (1, 0.65))),
    Segment(4275, 6005, "Mulsanne Straight Part 2"),
    Segment(6005, 6249, "Michelin / Second Mulsanne Chicane", 88, RIGHT,
            ((0, 0.7), (0.15, -0.65), (0.47, 0.85), (1, -0.65))),
    Segment(6249, 7563, "Mulsanne Straight Part 3 (Kink)"),
    Segment(7563, 7798, "Mulsanne Corner Hairpin", 62, RIGHT,
            ((0, -1), (0.35, -0.65), (0.79, 0.9), (1, 0.25))),
    Segment(7798, 9811, "Indianapolis Approach"),
    Segment(9811, 9945, "Indianapolis", 90, LEFT,
            ((0, 0.9), (0.34, -0.8), (1, 0.7))),
    Segment(9945, 10135, "Indianapolis to Arnage"),
    Segment(10135, 10205, "Arnage", 54, RIGHT,
            ((0, -0.8), (0.51, 0.65), (1, 0.3))),
    Segment(10205, 11471, "Arnage to Porsche Curves Blast"),
    Segment(11471, 13194, "Porsche Curves", 215, RIGHT, (
        (0, -0.8), (0.07, 0.68), (0.29, -0.7), (0.47, 0.7),
        (0.58, -0.65), (0.82, 0.5), (1, 0.65),
    )),
    Segment(13194, 13510, "Ford Chicanes", 45.5, LEFT, (
        (0, 0.65), (0.17, -0.7), (0.29, 0.65), (0.51, -0.65),
        (0.66, 0.65), (1, -0.25),
    )),
    Segment(13510, 13626, "Main Pit Straight to Start/Finish"),
)
ENDS = np.array([segment.end for segment in SEGMENTS])
STARTS = np.array([segment.start for segment in SEGMENTS])
RADII = np.array([segment.radius for segment in SEGMENTS])
DIRECTIONS = np.array([segment.direction for segment in SEGMENTS])
IS_CORNER = np.isfinite(RADII)
CORNER_STARTS = STARTS[IS_CORNER]
CORNER_RADII = RADII[IS_CORNER]
CURVATURE = 1 / RADII
# Weight by metres of track and keep whole sectors tied at the cutoff.
POLICY_CORNER_CURVATURE = float(np.percentile(np.repeat(CURVATURE, ENDS - STARTS), 70))
POLICY_CORNERS = (CURVATURE > 0) & (CURVATURE >= POLICY_CORNER_CURVATURE)
POLICY_CORNER_STARTS = STARTS[POLICY_CORNERS]
POLICY_CORNER_ENDS = ENDS[POLICY_CORNERS]
PORSCHE_START = next(s.start for s in SEGMENTS if s.name == "Porsche Curves")


def _exit_straight_length(index):
    length = 0
    for offset in range(1, len(SEGMENTS)):
        following = SEGMENTS[(index + offset) % len(SEGMENTS)]
        if following.kind == "CORNER":
            break
        length += following.end - following.start
    return length


EXIT_STRAIGHT_LENGTH = np.array([_exit_straight_length(i) for i in range(len(SEGMENTS))])
EXIT_PRIORITY = IS_CORNER & (EXIT_STRAIGHT_LENGTH > 800)
EXIT_BRAKE_MARGIN = np.where(EXIT_PRIORITY[IS_CORNER], 7.0, 0.0)
ENTRY_PACE = np.where(EXIT_PRIORITY, 0.975, 1.0)


def _line_profiles():
    # Ease onto and off each straight so consecutive line profiles meet.
    corners = [
        s.line or ((0, -s.direction), (0.5, s.direction), (1, -s.direction))
        for s in SEGMENTS
    ]
    profiles = []
    for i, segment in enumerate(SEGMENTS):
        if IS_CORNER[i]:
            profiles.append(corners[i])
            continue
        before = corners[i - 1][-1][1]
        after = corners[(i + 1) % len(SEGMENTS)][0][1]
        blend = min(0.49, 95 / (segment.end - segment.start))
        profiles.append(((0, before), (blend, 0), (1 - blend, 0), (1, after)))

    size = max(map(len, profiles))
    return np.array([line + (line[-1],) * (size - len(line)) for line in profiles])


LINE_PROFILES = _line_profiles()
LINE_ENTRY = LINE_PROFILES[:, 0, 1]


@dataclass(frozen=True, slots=True)
class CarClass:
    top_speed: float
    acceleration: float
    braking: float
    lateral_grip: float
    corner_pace: float
    porsche_pace: float
    fuel_laps: float
    base_mass: float


CLASSES = {
    # Race targets leave margin below the traction threshold through the
    # modeled corner complexes. The fast Porsche sweepers carry more speed.
    "HY": CarClass(95.0, 10.5, 28.0, 27.5, 0.833, 0.958, 13.5, 1030.0),
    "GT3": CarClass(80.5, 7.2, 19.5, 19.0, 0.933, 0.937, 15.5, 1300.0),
}

@dataclass(frozen=True, slots=True)
class Archetype:
    top_speed: float = 1.0
    grip: float = 1.0
    launch: float = 1.0
    wear: float = 1.0
    hazard: float = 1.0


ARCHETYPES = {
    "Toyota GR010": Archetype(1.000, 1.012, 1.010, 0.94, 0.45),
    "BMW M Hybrid V8": Archetype(1.008, 1.004, 1.008, 0.98, 1.00),
    "Ferrari 499P": Archetype(1.005, 1.002, 1.006, 1.01, 1.05),
    "Cadillac V-Series.R": Archetype(1.011, 0.998, 1.009, 1.02, 1.15),
    "Alpine A424": Archetype(1.012, 0.994, 0.998, 1.03, 0.85),
    "Aston Martin Valkyrie": Archetype(1.013, 0.986, 0.974, 1.08, 1.10),
    "Peugeot 9X8": Archetype(0.994, 0.985, 0.992, 1.04, 0.80),
    "Genesis GMR-001": Archetype(0.998, 0.984, 0.990, 1.09, 1.55),
    "Porsche 911 GT3 R": Archetype(1.000, 1.010, 1.006, 0.95, 0.82),
    "Ferrari 296 GT3": Archetype(1.005, 1.004, 1.011, 0.98, 1.04),
    "Corvette Z06 GT3.R": Archetype(1.011, 0.993, 1.010, 1.04, 1.12),
    "BMW M4 GT3": Archetype(1.007, 0.999, 1.002, 1.01, 0.94),
    "Aston Martin Vantage GT3": Archetype(0.998, 1.008, 1.004, 0.99, 0.97),
}
DEFAULT_ARCHETYPE = Archetype()


# Model, number and two main livery colours. The roster spans multiple seasons.
LIVERIES = {
    "HY": (
        ("Porsche 963", "6", "#e52f44", "#f1f3f7"),
        ("Ferrari 499P", "50", "#ec2832", "#ffd14a"),
        ("Toyota GR010", "8", "#cbd3dc", "#f93e50"),
        ("Cadillac V-Series.R", "12", "#1b2832", "#e9b65a"),
        ("BMW M Hybrid V8", "15", "#3b8eff", "#ff4560"),
        ("Alpine A424", "35", "#277bff", "#a4c8ff"),
        ("Peugeot 9X8", "93", "#c7ccd0", "#e92943"),
        ("Aston Martin Valkyrie", "007", "#147c69", "#bbf767"),
        ("Genesis GMR-001", "17", "#303943", "#ff682e"),
        ("Toyota GR010", "7", "#cbd3dc", "#f93e50"),
        ("Ferrari 499P", "51", "#ec2832", "#ffd14a"),
        ("BMW M Hybrid V8", "20", "#3b8eff", "#ff4560"),
        ("Cadillac V-Series.R", "38", "#2946a3", "#f1f3f7"),
        ("Alpine A424", "36", "#277bff", "#a4c8ff"),
        ("Aston Martin Valkyrie", "009", "#147c69", "#bbf767"),
        ("Peugeot 9X8", "94", "#c7ccd0", "#e92943"),
        ("Genesis GMR-001", "19", "#303943", "#ff682e"),
        ("Ferrari 499P", "83", "#efc126", "#c42b35"),
        ("Cadillac V-Series.R", "101", "#1b2832", "#e9b65a"),
    ),
    "GT3": (
        ("Porsche 911 GT3 R", "85", "#ef66a8", "#f8bae0"),
        ("Ferrari 296 GT3", "21", "#a9b1bc", "#e9364d"),
        ("Ford Mustang GT3", "77", "#e8edf5", "#244da4"),
        ("Corvette Z06 GT3.R", "33", "#ffd037", "#252932"),
        ("Lexus RC F GT3", "87", "#424955", "#ee4d30"),
        ("Aston Martin Vantage GT3", "27", "#315eab", "#edf2fa"),
        ("McLaren 720S GT3", "59", "#ff8626", "#242937"),
        ("BMW M4 GT3", "31", "#3284ce", "#ff8d31"),
        ("Mercedes-AMG GT3", "61", "#353b45", "#cce33a"),
        ("Lamborghini Huracán GT3 EVO2", "60", "#e7e737", "#191d24"),
    ),
}


def sector_at(y):
    """Segment index and continuous ideal lateral position."""
    y = np.asarray(y) % TRACK_LENGTH
    index = np.searchsorted(ENDS, y, side="right")
    fraction = (y - STARTS[index]) / (ENDS[index] - STARTS[index])
    profile = LINE_PROFILES[index]
    left = np.sum(profile[..., 0] <= fraction[..., None], axis=-1) - 1
    rows = np.arange(left.size)
    points = profile.reshape(left.size, profile.shape[-2], 2)
    start, from_x = points[rows, left.ravel()].T
    end, to_x = points[rows, left.ravel() + 1].T
    t = (fraction.ravel() - start) / (end - start)
    line = from_x + (to_x - from_x) * (0.5 - 0.5 * np.cos(np.pi * t))
    return index, line.reshape(y.shape)


def apex_scalar(x, ideal, is_corner):
    """Effective-radius factor from position on the continuous racing line."""
    on_track = np.abs(x) <= ON_TRACK_LIMIT
    corner_line = np.maximum(0.74, 1.0 - 0.13 * np.abs(x - ideal))
    return np.where(on_track, np.where(is_corner, corner_line, 1.0), 0.52)


def thermal_grip(temp):
    return np.interp(temp, [45.0, 85.0, 102.0, 112.0], [0.86, 1.0, 1.0, 0.91])


def wear_grip(wear):
    wear = np.asarray(wear)
    return np.maximum(0.35, 1.0 - 0.14 * wear - 0.28 * np.maximum(0.0, wear - 0.72)**2)


def tire_scalar(temp, wear):
    return SOFT_PEAK_GRIP * thermal_grip(temp) * wear_grip(wear)


def ballast_scalar(base_mass, ballast_kg):
    return base_mass / (base_mass + ballast_kg)


def mass_scalar(fuel_frac):
    return 1.0 - 0.015 * np.clip(fuel_frac, 0, 1)


def air_scalars(gap, in_line):
    """Straight tow and corner grip for the closest eligible leader."""
    return (
        np.where((gap > 8.0) & (gap <= WAKE_LENGTH) & in_line, 1.04, 1.0),
        np.where(gap <= 25.0, DIRTY_AIR_GRIP, 1.0),
    )


def braking_target(y, speed, grip, braking, pace=1.0, margin=0.0):
    """Kinematic speed envelope using the distance needed for each corner."""
    distance = (CORNER_STARTS - y[:, None]) % TRACK_LENGTH
    corner_speed_sq = grip[:, None] * CORNER_RADII * np.square(pace)
    twice_decel = 2 * BRAKING_EFFICIENCY * braking[:, None]
    brake_distance = np.divide(
        np.maximum(0.0, speed[:, None]**2 - corner_speed_sq), twice_decel,
        out=np.zeros_like(distance), where=twice_decel > 0,
    )
    # Account for motion during the current tick when testing the entry.
    remaining = np.maximum(0.0, distance - speed[:, None] * DT - margin)
    limit = np.sqrt(corner_speed_sq + twice_decel * remaining)
    return np.min(np.where(remaining <= np.maximum(LOOKAHEAD, brake_distance), limit, inf), axis=1)


@dataclass(frozen=True, slots=True)
class Entry:
    id: str
    category: str
    model: str
    number: str
    color: str
    accent: str


class Simulation:
    """Own the fleet, update it in fixed 50 ms steps, and expose JSON-ready state."""

    def __init__(self, hypercars: int = 12, gt3: int = 16, seed: int | None = None, stint_speed: int = 1,
                 *, problems_enabled: bool = False, crashes_enabled: bool = False, hazard_mult: float = 1.0,
                 tick_observer=None, hypercar_policy="selective", gt3_policy="hold_line"):
        if not isfinite(hazard_mult) or hazard_mult < 0:
            raise ValueError("Mechanical hazard multiplier must be finite and nonnegative.")
        self.hazard_mult = hazard_mult
        self.tick_observer = tick_observer
        self.problems_enabled = problems_enabled
        self.crashes_enabled = crashes_enabled
        self.set_traffic_policies(hypercar_policy, gt3_policy)
        self.set_stint_speed(stint_speed)
        self.reset(hypercars, gt3, seed=seed)

    def set_traffic_policies(self, hypercar_policy=None, gt3_policy=None):
        if hypercar_policy is not None and hypercar_policy not in ("greedy", "selective"):
            raise ValueError("Hypercar policy must be greedy or selective.")
        if gt3_policy is not None and gt3_policy not in ("hold_line", "yield"):
            raise ValueError("LMGT3 policy must be hold_line or yield.")
        if hypercar_policy is not None:
            self.hypercar_policy = hypercar_policy
        if gt3_policy is not None:
            self.gt3_policy = gt3_policy

    def set_stint_speed(self, speed: int):
        if type(speed) is not int or speed not in (1, 4):
            raise ValueError("Stint speed must be 1 or 4.")
        self.stint_speed = speed

    def reset(self, hypercars: int | None = None, gt3: int | None = None, *, seed: int | None = None):
        hypercars = self.hypercars if hypercars is None else hypercars
        gt3 = self.gt3 if gt3 is None else gt3
        if type(hypercars) is not int or not 0 <= hypercars <= MAX_HYPERCARS:
            raise ValueError(f"Hypercar count must be an integer from 0 to {MAX_HYPERCARS}.")
        self._validate_gt3(gt3)
        self.active_seed = int.from_bytes(os.urandom(4), "big") if seed is None else seed
        self.rng = np.random.default_rng(self.active_seed)
        self.hypercars = hypercars
        self.gt3 = 0
        self.steps = 0
        self.overshoots = 0
        self.generation = getattr(self, "generation", -1) + 1
        self.entries: list[Entry] = []
        self.progress = np.empty(0)
        self.grid_car = np.empty(0, dtype=bool)
        self.timing_line = np.empty(0)
        self.timed_from = np.empty(0)
        self.x = np.empty(0)
        self.target_x = np.empty(0)
        self.vx = np.empty(0)
        self.decel = np.empty(0)
        self.throttle = np.empty(0)
        self.sigma_air = np.empty(0)
        self.pass_leader = np.empty(0, dtype=int)
        self.pass_tow = np.empty(0)
        self.pushing = np.empty(0, dtype=bool)
        self.speed = np.empty(0)
        self.integrated_speed = np.empty(0)
        self.speed_override = np.empty(0, dtype=bool)
        self.warnings = np.empty(0, dtype=int)
        self.laps = np.empty(0, dtype=int)
        self.lap_times = np.empty(0)
        self.last_lap = np.empty(0)
        self.parameters = np.empty((0, 4))
        self.pace = np.empty((0, len(SEGMENTS)))
        self.driver_style = np.empty((0, 4))
        self.fuel_frac = np.empty(0)
        self.fuel_per_m = np.empty(0)
        self.tire_wear = np.empty(0)
        self.tire_temp = np.empty(0)
        self.traffic_mem = np.empty(0)
        self.pit_armed = np.empty(0, dtype=bool)
        self.pit_phase = np.empty(0, dtype=np.int8)
        self.pit_origin = np.empty(0)
        self.pit_box = np.empty(0)
        self.pit_remaining = np.empty(0)
        self.pit_total = np.empty(0)
        self.pit_fresh_tires = np.empty(0, dtype=bool)
        self.pit_stops = np.empty(0, dtype=int)
        self.impact_rng = self.rng
        self.launch_delay = np.empty(0)
        self.lap_jitter = np.empty(0)
        self.archetype_factors = np.empty((0, 3))
        self.impact_until = np.empty((0, 0))
        self.contact_latched = np.empty((0, 0), dtype=bool)
        self.ballast_kg = np.empty(0)
        for field, default in INCIDENT_FIELDS.items():
            setattr(self, field, np.empty(0, dtype=type(default)))
        self.incidents = deque(maxlen=16)
        self.incident_id = 0
        self.fcy_until = -inf
        self.fcy_cooldown_until = -inf
        self.suspended_until = -inf
        self.restart_grace_until = -inf
        self.local_yellows = []
        for slot in range(hypercars):
            self._add_grid_car("HY", slot, first_y=0.0)
        self.set_gt3_count(gt3)

    @property
    def time(self) -> float:
        return round(self.steps * DT, 5)

    @staticmethod
    def _validate_gt3(count):
        if type(count) is not int or not 0 <= count <= MAX_GT3:
            raise ValueError(f"LMGT3 count must be an integer from 0 to {MAX_GT3}.")

    def _add_grid_car(self, category, slot, first_y):
        row, side = divmod(slot, 2)
        self._add_car(category, slot, first_y - row * GRID_ROW_SPACING, grid_x=(-0.45, 0.45)[side])

    def _add_car(self, category, slot, progress, *, grid_x=None):
        roster = LIVERIES[category]
        model, number, color, accent = roster[slot % len(roster)]
        if slot >= len(roster):
            number = str((900 if category == "HY" else 200) + slot)
        self.entries.append(Entry(f"{category}-{slot + 1}", category, model, number, color, accent))
        self.impact_until = np.pad(self.impact_until, ((0, 1), (0, 1)), constant_values=-inf)
        self.contact_latched = np.pad(self.contact_latched, ((0, 1), (0, 1)))
        spec = CLASSES[category]
        archetype = ARCHETYPES.get(model, DEFAULT_ARCHETYPE)
        ballast_kg = MANUFACTURER_BALLAST_KG.get(model.split(maxsplit=1)[0], 0.0)
        self.ballast_kg = np.append(self.ballast_kg, ballast_kg)
        self.archetype_factors = np.vstack((self.archetype_factors, [archetype.launch, archetype.wear, archetype.hazard]))
        for field, default in INCIDENT_FIELDS.items():
            value = category == "GT3" if field == "is_gt3" else default
            setattr(self, field, np.append(getattr(self, field), value))
        # Each grid slot gets its own seeded micro-variation. Injecting traffic
        # cannot perturb the Hypercar parameters or reroll existing cars.
        rng = np.random.default_rng([self.active_seed, category == "GT3", slot])
        params = np.array([spec.top_speed * archetype.top_speed, spec.acceleration,
                           spec.braking, spec.lateral_grip * archetype.grip])
        params *= rng.uniform(0.997, 1.003, len(params))
        self.parameters = np.vstack((self.parameters, params))
        # Passing threshold, side preference, following time and pace phase.
        style = rng.uniform([0.35, -0.65, 0.26, 0.0], [1.20, 0.65, 0.35, 2 * np.pi])
        self.driver_style = np.vstack((self.driver_style, style))
        # Keep the calibrated warm race targets while Softs raise physical grip.
        pace = np.where(STARTS == PORSCHE_START, spec.porsche_pace, spec.corner_pace) / sqrt(SOFT_PEAK_GRIP)
        self.pace = np.vstack((self.pace, pace))
        if grid_x is None:
            index, x = sector_at(progress)
            inertia = ballast_scalar(spec.base_mass, ballast_kg)
            grip = params[3:4] * inertia**0.45
            speed = min(61.0, 0.92 * params[0], pace[index] * sqrt(grip[0] * RADII[index]))
            speed = min(speed, braking_target(np.array([progress % TRACK_LENGTH]), np.array([speed]),
                                              grip, params[2:3] * 0.985 * inertia,
                                              pace[IS_CORNER])[0])
        else:
            x, speed = grid_x, GRID_SPEED
        self.progress = np.append(self.progress, progress)
        self.launch_delay = np.append(self.launch_delay, self.rng.uniform(0.0, 0.35) if grid_x is not None else 0.0)
        self.lap_jitter = np.append(self.lap_jitter, self.rng.normal(0.0, 0.15))
        self.grid_car = np.append(self.grid_car, grid_x is not None)
        timing_line = 0.0 if grid_x is not None else np.ceil(progress / TRACK_LENGTH) * TRACK_LENGTH
        self.timing_line = np.append(self.timing_line, timing_line)
        self.timed_from = np.append(self.timed_from, self.time if progress == timing_line else np.nan)
        self.x = np.append(self.x, x)
        self.target_x = np.append(self.target_x, x)
        self.vx = np.append(self.vx, 0.0)
        self.decel = np.append(self.decel, 0.0)
        self.throttle = np.append(self.throttle, 0.0)
        self.sigma_air = np.append(self.sigma_air, 1.0)
        self.pass_leader = np.append(self.pass_leader, -1)
        self.pass_tow = np.append(self.pass_tow, 0.0)
        self.pushing = np.append(self.pushing, False)
        self.speed = np.append(self.speed, speed)
        self.integrated_speed = np.append(self.integrated_speed, speed)
        self.speed_override = np.append(self.speed_override, False)
        self.warnings = np.append(self.warnings, 0)
        self.laps = np.append(self.laps, 0)
        self.lap_times = np.append(self.lap_times, 0.0)
        self.last_lap = np.append(self.last_lap, 0.0)
        self.fuel_frac = np.append(self.fuel_frac, 1.0)
        self.fuel_per_m = np.append(self.fuel_per_m, 1 / (spec.fuel_laps * TRACK_LENGTH))
        self.tire_wear = np.append(self.tire_wear, 0.0)
        self.tire_temp = np.append(self.tire_temp, GRID_TIRE_TEMP)
        self.traffic_mem = np.append(self.traffic_mem, 0.0)
        self.pit_armed = np.append(self.pit_armed, False)
        self.pit_phase = np.append(self.pit_phase, np.int8(PitPhase.RACE))
        self.pit_origin = np.append(self.pit_origin, 0.0)
        stall = next(stall for stall in PIT_STALLS if stall not in self.pit_box)
        self.pit_box = np.append(self.pit_box, stall)
        self.pit_remaining = np.append(self.pit_remaining, 0.0)
        self.pit_total = np.append(self.pit_total, 0.0)
        self.pit_fresh_tires = np.append(self.pit_fresh_tires, False)
        self.pit_stops = np.append(self.pit_stops, 0)

    def set_gt3_count(self, count: int):
        """Inject or remove LMGT3 traffic without restarting the Hypercar run."""
        self._validate_gt3(count)
        if count < self.gt3:
            end = self.hypercars + count
            self.entries = self.entries[:end]
            for field in ("progress", "grid_car", "timing_line", "timed_from",
                          "x", "target_x", "vx", "decel", "throttle", "sigma_air", "pass_leader", "pass_tow", "pushing", "speed",
                          "integrated_speed", "speed_override", "warnings", "laps",
                          "lap_times", "last_lap", "launch_delay", "lap_jitter", "parameters", "pace", "driver_style", "fuel_frac",
                          "fuel_per_m", "tire_wear", "tire_temp", "traffic_mem", "pit_armed",
                          "pit_phase", "pit_origin", "pit_box", "pit_remaining", "pit_total",
                          "pit_fresh_tires", "pit_stops", "archetype_factors", "ballast_kg", *INCIDENT_FIELDS):
                setattr(self, field, getattr(self, field)[:end])
            self.pass_leader[self.pass_leader >= end] = -1
            self.impact_until = self.impact_until[:end, :end].copy()
            self.contact_latched = self.contact_latched[:end, :end].copy()
        elif not self.steps:
            first_gt3_y = (-((self.hypercars - 1) // 2) * GRID_ROW_SPACING - GRID_CLASS_GAP
                           if self.hypercars else 0.0)
            for slot in range(self.gt3, count):
                self._add_grid_car("GT3", slot, first_y=first_gt3_y)
        else:
            self._inject_gt3(count)
        self.gt3 = count

    def _inject_gt3(self, count):
        field = self.progress[:self.hypercars] if self.hypercars else self.progress
        leader = float(np.max(field)) if field.size else 0.0
        anchor = min(leader, np.max(self.progress[self.hypercars:])) if self.gt3 else leader
        # A small packet ahead of the leader makes the first catch observable.
        # Its physical position may be ahead, while its race progress is behind.
        for slot in range(self.gt3, count):
            offset = 116 + slot * 38 if slot < 5 else 530 + (slot - 5) * 507
            progress = leader + offset
            while True:
                _, x = sector_at(progress)
                separation = (self.progress - progress) % TRACK_LENGTH
                occupied = ~self.despawned & (np.abs(self.x - x) < PASS_CLEARANCE)
                if not np.any(occupied & ((separation < 24) | (separation > TRACK_LENGTH - 24))):
                    break
                progress += 27.0
            progress = anchor - (anchor - progress) % TRACK_LENGTH
            self._add_car("GT3", slot, progress)

    def _radio(self, kind, message, car=None, *, location=None):
        if car is not None:
            entry = self.entries[car]
            message = f"#{entry.number} {entry.model} — {message}"
            location = (self.progress[car] % TRACK_LENGTH, self.x[car])
        event = {"id": self.incident_id, "time": self.time, "kind": kind, "message": message}
        if location is not None:
            event["y"], event["x"] = map(float, location)
        self.incident_id += 1
        self.incidents.append(event)

    def _deploy_fcy(self, seconds, car, reason):
        if self.time < max(self.suspended_until, self.fcy_cooldown_until, self.fcy_until + FCY_COOLDOWN):
            return False
        self.fcy_until = self.time + seconds
        y = self.progress[car] % TRACK_LENGTH
        segment = SEGMENTS[int(np.searchsorted(ENDS, y, side="right"))]
        self._radio("fcy", f"FCY DEPLOYED — {reason} at {segment.name}")
        return True

    def _clear_wreck(self, car):
        self._retire(car, 1 if self.x[car] >= 0 else -1)
        self.marshal_clearing[car] = True
        self._radio("clearance", "Marshals clearing stranded car to the runoff", car)

    def _suspend_race(self, cars, origin):
        if self.time >= self.suspended_until:
            self.suspended_until = self.time + SUSPENSION_SECONDS
            self.fcy_until = -inf
            self._radio("red", "RED FLAG — Race suspended to clear a blocked circuit", origin)
        for car in cars:
            if not self.marshal_clearing[car] and abs(self.x[car]) <= ON_TRACK_LIMIT:
                self._clear_wreck(car)

    def _runoff(self, car, side, seconds):
        self.runoff_x[car] = side * 1.85
        self.runoff_until[car] = self.time + seconds
        self.pushing[car] = False
        self.pass_leader[car] = -1

    def _retire(self, car, side):
        self.retired[car] = True
        self.rejoin_pending[car] = False
        self.rejoin_merging[car] = False
        self.reverse_left[car] = self.reverse_speed[car] = 0.0
        self.no_collision_until[car] = -inf
        self.pit_armed[car] = False
        self.pit_phase[car] = PitPhase.RACE
        self._runoff(car, side, inf)
        self.runoff_x[car] = side * 1.95

    def _despawn_stationary(self, advance, previous_x):
        # Count actual movement, including reverse and lateral recovery.
        eligible = ~self.despawned & (self.pit_phase != PitPhase.SERVICE)
        stationary = eligible & (np.abs(advance) <= 1e-9) & (np.abs(self.x - previous_x) <= 1e-9)
        self.stationary_ticks[stationary] += 1
        self.stationary_ticks[~stationary] = 0
        for car in np.flatnonzero(self.stationary_ticks >= STATIONARY_DESPAWN_TICKS):
            self.despawn_pit_phase[car] = self.pit_phase[car]
            self._retire(car, 1 if self.x[car] >= 0 else -1)
            self.despawned[car] = True
            self.target_x[car] = self.runoff_x[car] = self.x[car]
            self.speed[car] = self.throttle[car] = 0.0
            self.spin_until[car] = -inf
            self.pileup[car] = self.marshal_clearing[car] = False
            self._radio("clearance", "Vehicle removed after 60 seconds stationary", car)

    def adjust_ballast(self, car_id: str, *, reset: bool = False) -> float:
        """Add 10 kg up to the limit, or remove all ballast for a demo run."""
        for i, entry in enumerate(self.entries):
            if entry.id == car_id:
                self.ballast_kg[i] = 0.0 if reset else min(MAX_BALLAST_KG, self.ballast_kg[i] + BALLAST_STEP_KG)
                return float(self.ballast_kg[i])
        raise ValueError("That car is no longer in the field.")

    def trigger_problem(self, car_id: str, problem: Problem) -> Entry:
        """Apply a chosen demo fault independently of the random incident switch."""
        if not isinstance(problem, Problem) or problem == Problem.NONE:
            raise ValueError("Choose a mechanical problem.")
        for car, entry in enumerate(self.entries):
            if entry.id != car_id:
                continue
            if self.retired[car]:
                raise ValueError("That car has retired. Choose another car.")
            if self.problem[car] != Problem.NONE:
                raise ValueError("That car already has a mechanical problem. Choose another car.")
            if self.pit_phase[car] != PitPhase.RACE or self.runoff_until[car] > self.time:
                raise ValueError("Choose a car on the racing surface or grid.")
            self._mechanical_event(car, problem)
            return entry
        raise ValueError("That car is no longer in the field. Choose another car.")

    def _mechanical_event(self, car, problem):
        self.problem[car] = problem
        if problem == Problem.PUNCTURE:
            self.pit_armed[car] = True
            self._radio("puncture", "Slow Puncture, Boxing", car)
        elif problem == Problem.HYBRID_RESET:
            self.problem_until[car] = self.time + 18
            self._radio("hybrid_reset", "Hybrid/Sensor Reset (18 s)", car)
        elif problem == Problem.BRAKE_FADE:
            y = self.progress[car] % TRACK_LENGTH
            self.fade_at[car] = self.progress[car] + np.min((CORNER_STARTS - y) % TRACK_LENGTH)
            self.problem_until[car] = inf
            self._radio("brake_fade", "Brake Fade, Approaching Next Corner", car)
        elif problem == Problem.TERMINAL_DNF:
            self._retire(car, 1 if self.x[car] >= 0 else -1)
            self.local_yellows.append((self.progress[car] % TRACK_LENGTH, self.time + 12))
            self._radio("terminal_dnf", "Stopped With Mechanical Failure — DNF / Local Yellow", car)

    def _update_incidents(self):
        if self.suspended_until != -inf and self.time >= self.suspended_until:
            self.fcy_cooldown_until = max(self.fcy_cooldown_until, self.suspended_until + FCY_COOLDOWN)
            self.suspended_until = -inf
            self.restart_grace_until = self.time + 5.0
            self._radio("green", "GREEN FLAG — Circuit clear, race resumed")
        if self.fcy_until != -inf and self.time >= self.fcy_until:
            self.fcy_cooldown_until = self.fcy_until + FCY_COOLDOWN
            self.fcy_until = -inf
            self._radio("green", "GREEN FLAG — Full Course Yellow Ended")
        self.pileup &= (self.pit_phase == PitPhase.RACE) & (self.speed < WRECK_LIMIT - 1e-8)
        if np.any(self.rejoin_pending | self.pileup):
            stranded = ((self.rejoin_pending | self.pileup) & ~self.retired
                        & (self.pit_phase == PitPhase.RACE) & (self.spin_until <= self.time)
                        & (np.abs(self.x) < 0.75) & (self.speed < 2.0))
            self.stranded_since[~stranded] = -inf
            newly_stranded = stranded & (self.stranded_since == -inf)
            self.stranded_since[newly_stranded] = self.time
            if self.time >= max(self.fcy_until, self.fcy_cooldown_until):
                candidates = np.flatnonzero(stranded & self.rejoin_pending & ~self.spin_fcy_reported
                                            & (self.time >= self.stranded_since + STRANDED_SPIN_SECONDS))
                if candidates.size and self._deploy_fcy(25, candidates[0], "Car stranded on the racing line"):
                    self.spin_fcy_reported[candidates[0]] = True
            for car in np.flatnonzero(stranded & (self.time >= self.stranded_since + WRECK_CLEAR_SECONDS)):
                self._clear_wreck(car)
        stopped = ((self.pit_phase == PitPhase.RACE) & ~self.retired & ~self.rejoin_pending
                   & (self.spin_until <= self.time) & (self.speed < 1) & (np.abs(self.x) <= ON_TRACK_LIMIT)
                   & (self.time >= max(self.suspended_until, self.restart_grace_until)))
        self.stopped_since[~stopped] = -inf
        self.stopped_since[stopped & (self.stopped_since == -inf)] = self.time
        for car in np.flatnonzero(stopped & (self.time >= self.stopped_since + WRECK_CLEAR_SECONDS)):
            ahead = (self.progress - self.progress[car]) % TRACK_LENGTH
            queued = ~self.despawned & (ahead > 0) & (ahead <= 25) & (np.abs(self.x - self.x[car]) < CRASH_WIDTH)
            if not np.any(queued):
                self._clear_wreck(car)
        self.local_yellows = [(y, until) for y, until in self.local_yellows if until > self.time]
        recovering = ((self.problem == Problem.HYBRID_RESET) | (self.problem == Problem.BRAKE_FADE))
        recovering &= ~self.despawned & (self.time >= self.problem_until)
        for car in np.flatnonzero(recovering):
            self._radio("green", "Systems Recovered", car)
        self.problem[recovering] = Problem.NONE
        if self.problems_enabled:
            eligible = ((self.problem == Problem.NONE) & ~self.retired & (self.pit_phase == PitPhase.RACE)
                        & (self.progress >= GRID_LANE_HOLD) & (self.runoff_until <= self.time))
            cars = np.flatnonzero(eligible)
            probability = -np.expm1(-MECHANICAL_RATE * DT * self.hazard_mult * self.archetype_factors[cars, 2])
            for car in cars[self.rng.random(cars.size) < probability]:
                outcome = np.searchsorted([0.35, 0.65, 0.85], self.rng.random(), side="right") + 1
                self._mechanical_event(car, Problem(outcome))
        fading = (~self.despawned & (self.problem == Problem.BRAKE_FADE) & (self.progress >= self.fade_at) &
                  (self.pit_phase == PitPhase.RACE))
        for car in np.flatnonzero(fading):
            index = np.searchsorted(ENDS, self.progress[car] % TRACK_LENGTH, side="right")
            if not IS_CORNER[index]:
                continue
            self._runoff(car, -DIRECTIONS[index], 2.5)
            self.rejoin_pending[car] = True
            self.rejoin_merging[car] = self.reverse_used[car] = False
            self.no_collision_until[car] = -inf
            self.tire_temp[car] += 25
            self.fade_at[car] = inf
            self.problem_until[car] = self.time + 2.5
            self._radio("gravel", "Brake Fade — Through the Gravel", car)

    def _local_yellow_mask(self, y):
        yellow = np.zeros(len(y), dtype=bool)
        for location, _ in self.local_yellows:
            distance = (location - y + TRACK_LENGTH / 2) % TRACK_LENGTH - TRACK_LENGTH / 2
            yellow |= (distance >= -75) & (distance <= 140)
        return yellow

    def _wreck_mask(self):
        on_road = self.pit_phase == PitPhase.RACE
        on_asphalt = np.abs(self.x) <= ON_TRACK_LIMIT
        stopped = on_asphalt & (self.speed < WRECK_SPEED)
        if self.time < max(self.suspended_until, self.restart_grace_until):
            stopped &= self.retired | self.pileup | self.rejoin_pending
        return ~self.despawned & on_road & ((self.spin_until > self.time) | (self.pileup & on_asphalt) | stopped)

    def _wreck_zones(self, y):
        wrecks = np.flatnonzero(self._wreck_mask())
        caution = np.zeros(len(y), dtype=bool)
        ahead = np.full(len(y), -1, dtype=int)
        if wrecks.size:
            distance = (y[wrecks] - y[:, None] + TRACK_LENGTH / 2) % TRACK_LENGTH - TRACK_LENGTH / 2
            caution = np.any((distance >= -WRECK_DOWNSTREAM) & (distance <= WRECK_UPSTREAM), axis=1)
            approaching = np.where((distance > 0) & (distance <= WRECK_UPSTREAM), distance, inf)
            nearest = np.argmin(approaching, axis=1)
            in_range = np.isfinite(approaching[np.arange(len(y)), nearest])
            ahead[in_range] = wrecks[nearest[in_range]]
        return caution, ahead

    def _avoid_wrecks(self, ahead, gaps, race):
        for car in np.flatnonzero(race & (ahead >= 0) & ~self.rejoin_pending):
            wreck_x = self.x[ahead[car]]
            if abs(wreck_x) < 1e-8:
                wreck_x = -self.driver_style[car, 1]
            lane = -np.copysign(0.85, wreck_x)
            close = (gaps[car] <= PASS_FORWARD_CLEARANCE) | (gaps[:, car] <= PASS_REAR_CLEARANCE)
            occupied = np.any(close & (np.abs(self.x - lane) < CRASH_WIDTH))
            self.target_x[car] = self.x[car] if occupied else lane

    def _plan_fuel(self, y):
        next_entry = (PIT_ENTRY - y) % TRACK_LENGTH
        extra = next_entry + TRACK_LENGTH
        remaining = self.fuel_frac / (self.fuel_per_m * self.stint_speed)
        stretching = ((self.fuel_frac < 0.18) & (remaining < extra) &
                      (remaining >= PACE_CONSUMPTION[PaceMode.SAVE] * extra + 150))
        eligible = (self.pit_phase == PitPhase.RACE) & ~self.pit_armed & ~self.retired
        start = eligible & stretching & (self.stretch_until == -inf)
        self.stretch_until[start] = self.progress[start] + extra[start]
        return self.stretch_until > self.progress

    def _pace_modes(self, gaps, race, curve, dirty_air, yellow):
        rows = np.arange(len(self.x))
        rivals = (self.is_gt3[:, None] == self.is_gt3) & ~self.retired[None, :]
        separation = np.abs(self.progress[:, None] - self.progress)
        rivalry = np.any(rivals & (separation <= 85) & np.isfinite(gaps), axis=1)
        in_lap = self.pit_armed | (self.pit_phase == PitPhase.ENTRY)
        out_lap = (self.pit_stops > 0) & (self.progress < self.pit_origin + TRACK_LENGTH)
        push = (in_lap | out_lap | (rivalry & (dirty_air == 1.0))) & ~yellow
        push &= (self.progress >= GRID_LANE_HOLD) & (race | (self.pit_phase == PitPhase.ENTRY))
        same_line = np.where(lateral_overlap(self.x), gaps, inf)
        leader = np.argmin(same_line, axis=1)
        train = curve & (same_line[rows, leader] <= 28) & self.is_gt3[leader]
        save = race & (train | (self.stretch_until > self.progress))
        self.pace_mode[:] = np.where(save, PaceMode.SAVE, np.where(push, PaceMode.PUSH, PaceMode.STANDARD))
        self.pace_mode[self.retired] = PaceMode.STANDARD

    @staticmethod
    def _contact(dy, dx, relative_advance, relative_steer):
        # Intersect the time intervals where the two swept bounding boxes
        # overlap on each axis. A corner-to-corner touch has zero duration.
        start, end = 0.0, 1.0
        for delta, change, extent in ((dy, relative_advance, CRASH_LENGTH), (dx, relative_steer, CRASH_WIDTH)):
            if abs(change) < 1e-12:
                if abs(delta) >= extent:
                    return False
                continue
            a, b = sorted(((-extent - delta) / change, (extent - delta) / change))
            start, end = max(start, a), min(end, b)
        return start < end

    def _nudge_contact(self, cars, sides, displacement):
        for car, side in zip(cars, sides):
            edge = max(ON_TRACK_LIMIT, abs(self.x[car]))
            self.rub_x[car] = np.clip(self.x[car] + side * displacement, -edge, edge)
            self.rub_until[car] = self.time + SIDE_NUDGE_SECONDS

    def _impact(self, first, second, closing, next_speed, *, side_contact=False):
        cars = [first, second]
        self.impact_until[first, second] = self.impact_until[second, first] = self.time + IMPACT_COOLDOWN
        self.contact_latched[first, second] = self.contact_latched[second, first] = True
        self.reaction_until[cars] = -inf
        sides = ([-1, 1] if self.x[first] <= self.x[second] else [1, -1])
        number = self.entries[second].number
        opening = self.time < OPENING_SECONDS and np.all(self.laps[cars] == 0)
        if side_contact:
            next_speed[cars] -= np.minimum(0.8, 0.015 * next_speed[cars])
            self._nudge_contact(cars, sides, OPENING_NUDGE if opening else SIDE_NUDGE)
            self._radio("rub", f"Side Contact With #{number}", first)
            return
        energy = min(1.0, (closing / 32.0)**2)
        severity = 0.55 * energy + 0.45 * self.impact_rng.random()
        if opening and 0.42 <= severity < 0.72 and self.impact_rng.random() >= 0.5:
            severity = 0.0
        if severity < 0.42:
            if opening:
                next_speed[cars] -= np.minimum(0.8, 0.015 * next_speed[cars])
                self._nudge_contact(cars, sides, OPENING_NUDGE)
            else:
                next_speed[cars] *= 0.92
            self.aero[cars] *= 0.96
            self._radio("rub", f"Bumper Rub With #{number}", first)
        elif severity < 0.72:
            next_speed[cars] = np.minimum(next_speed[cars], SPIN_SPEED)
            self.damage_grip[cars] *= 0.88
            self.spin_until[cars] = self.time + SPIN_SECONDS
            self.rejoin_pending[cars] = True
            self.rejoin_merging[cars] = False
            self.reverse_left[cars] = self.reverse_speed[cars] = 0.0
            self.reverse_used[cars] = False
            self.no_collision_until[cars] = -inf
            self.stranded_since[cars] = -inf
            self.spin_fcy_reported[cars] = False
            for car, side in zip(cars, sides):
                self._runoff(car, side, SPIN_SECONDS)
                self.runoff_x[car] = self.x[car] = side * SPIN_RUNOFF_X
            self._radio("spin", f"Contact With #{number} — Spin and Gravel", first)
        elif severity < 0.91:
            self.repair[cars] = True
            self.pit_armed[cars] = True
            next_speed[cars] = np.minimum(next_speed[cars], 0.45 * self.parameters[cars, 0])
            self._radio("pileup", f"Suspension Damage With #{number}, Boxing", first)
            self._protect_pileup(cars, first)
        else:
            for car, side in zip(cars, sides):
                self._retire(car, side)
            next_speed[cars] = 0.0
            self._radio("fireball", f"Heavy Shunt With #{number} — Both Cars Retired", first)
            self._protect_pileup(cars, first, seconds=35)

    def _protect_pileup(self, cars, origin, seconds=25):
        self.pileup[cars] = True
        distance = (self.progress - self.progress[origin] + TRACK_LENGTH / 2) % TRACK_LENGTH - TRACK_LENGTH / 2
        blocked = self.pileup & (self.pit_phase == PitPhase.RACE) & (np.abs(distance) <= 35) & (
            np.abs(self.x) <= ON_TRACK_LIMIT)
        lanes = self.x[blocked]
        spans_track = np.any(lanes < -0.25) and np.any(lanes > 0.25)
        if lanes.size >= 3 and spans_track:
            self._suspend_race(np.flatnonzero(blocked), origin)
        else:
            self._deploy_fcy(seconds, origin, "Multi-car shunt")

    def _ghost_rejoin(self):
        return (self.spin_until <= self.time) & (self.rejoin_pending | (self.no_collision_until > self.time))

    def _plan_recovery(self, gaps, on_road, speed, target, spinning):
        recovering = self.rejoin_pending & ~spinning & ~self.retired & (self.runoff_until <= self.time)
        for car in np.flatnonzero(recovering):
            outside = self.runoff_x[car]
            entry = np.copysign(REJOIN_EDGE, outside)
            self.target_x[car] = outside
            if not self.rejoin_merging[car] and abs(self.x[car] - outside) > 1e-8:
                continue
            if speed[car] > REJOIN_SPEED + 1e-9:
                continue
            crawl_speed = min(speed[car], REJOIN_SPEED)
            merge_distance = abs(self.x[car] - entry) * LANE_WIDTH / REJOIN_HEADING_SLOPE
            acceleration_distance = (REJOIN_SPEED**2 - crawl_speed**2) / (2 * REJOIN_ACCEL)
            ramp_distance = min(merge_distance, acceleration_distance)
            ramp_time = (sqrt(crawl_speed**2 + 2 * REJOIN_ACCEL * ramp_distance) - crawl_speed) / REJOIN_ACCEL
            merge_time = ramp_time + (merge_distance - ramp_distance) / REJOIN_SPEED + 1.0
            low, high = sorted((self.x[car], entry))
            predicted_x = self.x + self.vx * min(merge_time, 0.5)
            alongside_path = ((np.maximum(self.x, predicted_x) > low - CRASH_WIDTH)
                              & (np.minimum(self.x, predicted_x) < high + CRASH_WIDTH))
            traffic = on_road & alongside_path
            # Leave a little extra room to start the turn so numerical changes
            # in the crawl prediction do not repeatedly abort an open merge.
            start_margin = 0.0 if self.rejoin_merging[car] else 0.75
            front = REJOIN_CLEARANCE + np.maximum(0, merge_distance + start_margin - speed * merge_time)
            rear = REJOIN_CLEARANCE + np.maximum(0, speed - min(speed[car], REJOIN_SPEED)) * merge_time
            blocked_ahead = traffic & (gaps[car] < front)
            blocked_behind = traffic & (gaps[:, car] < rear)
            # A follower holding the same runoff line at the same crawl speed
            # can let the car in front merge first. Real rear clearance still
            # applies when reversing or when the follower is closing.
            queued_behind = (self.rejoin_pending & ~self.rejoin_merging & (self.spin_until <= self.time)
                             & (self.x * outside > 0) & (np.abs(self.x) > ON_TRACK_LIMIT)
                             & (speed <= speed[car] + 1e-9)
                             & (gaps[:, car] >= MIN_HEADWAY))
            clear = not np.any(blocked_ahead | (blocked_behind & ~queued_behind))
            if self.reverse_left[car] > 0 or self.reverse_speed[car] > 0:
                target[car] = 0.0
                if clear or np.any(blocked_behind):
                    self.reverse_left[car] = 0.0
                continue
            if clear or (self.rejoin_merging[car] and abs(self.x[car]) <= ON_TRACK_LIMIT):
                self.rejoin_merging[car] = True
                self.target_x[car] = entry
            elif self.rejoin_merging[car]:
                self.rejoin_merging[car] = False
                self.no_collision_until[car] = -inf
            elif (not self.reverse_used[car] and np.any(blocked_ahead & (speed < REJOIN_SPEED))
                  and not np.any(blocked_behind)):
                self.reverse_used[car] = True
                self.reverse_left[car] = REVERSE_DISTANCE
                target[car] = 0.0

    def _reverse_step(self, gaps, next_x, advance):
        """Back up only in the runoff, leaving clearance after trailing cars advance."""
        for car in np.flatnonzero((self.reverse_left > 0) | (self.reverse_speed > 0)):
            if self.speed[car] > 1e-9 or self.retired[car]:
                continue
            previous = self.reverse_speed[car]
            target = min(REVERSE_SPEED, sqrt(2 * REVERSE_ACCEL * self.reverse_left[car]))
            speed = np.clip(target, max(0.0, previous - REVERSE_ACCEL * DT), previous + REVERSE_ACCEL * DT)
            distance = 0.5 * (previous + speed) * DT
            close_laterally = np.minimum(np.abs(self.x - self.x[car]), np.abs(next_x - self.x[car])) < CRASH_WIDTH
            clearance = np.min(np.where(close_laterally, gaps[:, car] - MIN_HEADWAY - advance, inf))
            distance = min(distance, self.reverse_left[car], max(0.0, clearance))
            if distance <= 1e-9:
                self.reverse_speed[car] = 0.0
                self.reverse_left[car] = 0.0
                continue
            self.reverse_speed[car] = speed
            self.reverse_left[car] = max(0.0, self.reverse_left[car] - distance)
            advance[car] = -distance

    def _reaction_errors(self, eligible, headway, closing):
        # An occasional late reaction lets a car actually run out of room.
        # No impact is generated unless its swept body reaches another car.
        closing_time = (headway - CRASH_LENGTH) / np.maximum(closing, 1.0)
        eligible &= (headway <= 25) & (closing > 5) & (closing_time < 1.2)
        eligible &= (self.reaction_until <= self.time) & ~self._ghost_rejoin()
        cars = np.flatnonzero(eligible)
        error = cars[self.rng.random(cars.size) < -np.expm1(-REACTION_ERROR_RATE * DT)]
        self.reaction_until[error] = self.time + np.clip(closing_time[error] + 0.15, 0.35, 1.3)
        return self.reaction_until > self.time

    def _check_crashes(self, gaps, next_x, advance, next_speed, traffic_speed):
        active = ~self.retired & (self.pit_phase == PitPhase.RACE)
        rejoining = self._ghost_rejoin()
        steer = next_x - self.x
        dy = np.where(gaps <= TRACK_LENGTH / 2, gaps, -gaps.T)
        lateral = np.abs(self.x[:, None] - self.x)
        overlap = (np.abs(dy) < CRASH_LENGTH) & (lateral < CRASH_WIDTH)
        # An ongoing rub is one incident even if it lasts past the cooldown.
        self.contact_latched &= overlap
        close = ((np.abs(dy) < CRASH_LENGTH + np.max(advance)) &
                 (lateral < CRASH_WIDTH + 2 * MAX_LAT_RATE * DT))
        available = (self.impact_until <= self.time) & ~self.contact_latched
        first, second = np.nonzero(np.triu(close & active[:, None] & active & available, k=1))
        for a, b in zip(first, second):
            # A chain impact earlier in this tick may have changed the pair.
            if (self.impact_until[a, b] > self.time or self.retired[a] or self.retired[b]
                    or self.spin_until[a] > self.time or self.spin_until[b] > self.time
                    or self.time < self.suspended_until):
                continue
            dx = self.x[b] - self.x[a]
            if rejoining[a] or rejoining[b]:
                # The merge itself is ghosted. A newly closing rear-end hit
                # remains possible once both cars are aligned and steering is settled.
                if (abs(dx) >= CRASH_WIDTH or abs(dy[a, b]) < CRASH_LENGTH
                        or abs(self.x[a]) > ON_TRACK_LIMIT or abs(self.x[b]) > ON_TRACK_LIMIT
                        or abs(steer[a]) > 1e-9 or abs(steer[b]) > 1e-9):
                    if overlap[a, b]:
                        self.contact_latched[a, b] = self.contact_latched[b, a] = True
                    continue
            longitudinal, lateral_step = advance[b] - advance[a], steer[b] - steer[a]
            dy_pair = dy[a, b]
            if self._contact(dy_pair, dx, longitudinal, lateral_step):
                if abs(dx) >= CRASH_WIDTH:
                    # For a diagonal approach, the later slab entry is the
                    # surface that makes contact first.
                    side = (abs(dy_pair) < CRASH_LENGTH
                            or (abs(dx) - CRASH_WIDTH) * abs(longitudinal)
                            >= (abs(dy_pair) - CRASH_LENGTH) * abs(lateral_step))
                else:
                    side = (abs(dy_pair) < CRASH_LENGTH
                            and abs(dx) * CRASH_LENGTH > abs(dy_pair) * CRASH_WIDTH)
                closing = np.hypot(traffic_speed[a] - traffic_speed[b], lateral_step * LANE_WIDTH / DT)
                self._impact(a, b, closing, next_speed, side_contact=side)

    def _wake(self, gaps):
        offsets = np.abs(self.x[None, :] - self.x[:, None])
        nearby = np.where((offsets <= WAKE_LATERAL_RANGE) & (gaps > 0), gaps, inf)
        leader = np.argmin(nearby, axis=1)
        rows = np.arange(len(self.x))
        return air_scalars(nearby[rows, leader], offsets[rows, leader] < LATERAL_OVERLAP)

    def _grid_is_settling(self):
        return self.time < OPENING_SECONDS or (
            len(self.entries) >= LARGE_GRID_SIZE and np.max(self.laps) < 2
            and np.any(self.grid_car & (self.laps == 0) & ~self.retired))

    def _traffic_protocol(self, y, segment, gaps, eligible):
        """Identify cross-class encounters before the standard steering and following rules."""
        if not self.gt3 or not self.hypercars:
            return np.zeros((4, len(y)), dtype=bool)
        rows = np.arange(len(y))
        ahead = np.where(self.is_gt3, gaps, inf)
        leader = np.argmin(ahead, axis=1)
        headway = ahead[rows, leader]
        closing = eligible & ~self.is_gt3 & (headway <= 110) & (self.speed > self.speed[leader])
        distances = (POLICY_CORNER_STARTS - y[:, None]) % TRACK_LENGTH
        next_corner = np.argmin(distances, axis=1)
        approach = distances[rows, next_corner]
        corner = POLICY_CORNERS[segment]
        greedy = closing & (corner | (approach <= 120)) & (self.hypercar_policy == "greedy")
        lift = closing & (approach >= 80) & (approach <= 120) & (self.hypercar_policy == "selective")
        corner_length = POLICY_CORNER_ENDS[next_corner] - POLICY_CORNER_STARTS[next_corner]
        self.selective_hold_to[lift] = self.progress[lift] + approach[lift] + corner_length[lift]
        selective_hold = (self.hypercar_policy == "selective") & (self.progress < self.selective_hold_to)
        following_hy = np.min(np.where(~self.is_gt3, gaps.T, inf), axis=1)
        gt3_controlled = eligible & self.is_gt3 & (following_hy <= 75)
        return greedy, lift, selective_hold, gt3_controlled

    def _plan_steering(self, y, segment, gaps, preferred, released, yellow, *,
                       greedy=False, restricted=False):
        rows = np.arange(len(y))
        next_segment = (segment + 1) % len(SEGMENTS)
        next_entry = LINE_ENTRY[next_segment]
        entry_distance = (STARTS[next_segment] - y) % TRACK_LENGTH
        entry_time = np.abs(self.x - next_entry) / MAX_LAT_RATE + DT
        next_tight = 1 / RADII[next_segment] >= PASS_MAX_CURVATURE
        lining_up = next_tight & (entry_distance <= self.speed * entry_time)

        _, racing_target = sector_at(y + self.speed * DT)
        self.pushing &= np.abs(self.target_x - self.x) > 1e-9
        can_pass = (released & (((1 / RADII[segment] < PASS_MAX_CURVATURE) & ~lining_up) | greedy)
                    & ~self.pushing & ~yellow & ~np.asarray(restricted))
        can_pass &= (np.abs(self.x) <= ON_TRACK_LIMIT) & (self.runoff_until <= self.time) & ~self._ghost_rejoin()
        pass_gap = gaps[rows, np.maximum(self.pass_leader, 0)]
        active_pass = (self.pass_leader >= 0) & ((pass_gap <= 75) | (pass_gap > TRACK_LENGTH - PASS_FINISH_CLEARANCE))
        late_pass = active_pass & (1 / RADII[segment] >= PASS_MAX_CURVATURE)
        passing = can_pass & active_pass
        self.pass_leader[~passing] = -1
        self.target_x = np.where(self.pushing | passing, self.target_x,
                                 np.where(released, racing_target, self.x))

        obstructions = np.where(lateral_overlap(self.x), gaps, inf)
        leader = np.argmin(obstructions, axis=1)
        headway = obstructions[rows, leader]
        # Use both front and rear clearance. A lane that still follows the
        # current leader's line is not an escape path, even at a larger gap.
        neighbors = np.isfinite(gaps) & ((gaps <= PASS_FORWARD_CLEARANCE) |
                                         (gaps >= TRACK_LENGTH - PASS_REAR_CLEARANCE))
        clearance = max(PASS_CLEARANCE, CRASH_WIDTH) if self.crashes_enabled else PASS_CLEARANCE
        near_lane = np.abs(PASS_OFFSETS[:, None] - self.x) < clearance
        occupied = np.any(neighbors[:, None, :] & near_lane, axis=2)
        target_lane = (self.target_x > 0).astype(int)
        hold = passing & (np.abs(self.target_x - self.x) > 1e-9) & occupied[rows, target_lane]
        self.target_x[hold] = self.x[hold]
        self.pass_leader[hold] = -1
        passing &= ~hold
        reserved = passing & (np.abs(self.target_x - self.x) > 1e-9)
        lane_reserved = (np.abs(PASS_OFFSETS[:, None] - self.target_x) < clearance) & reserved
        clear = ~(occupied | np.any(neighbors[:, None, :] & lane_reserved, axis=2))
        clear &= ~np.isfinite(headway[:, None]) | ~near_lane[:, leader].T
        travel = np.abs(PASS_OFFSETS - self.x[:, None])
        merge_time = (travel + np.abs(PASS_OFFSETS - next_entry[:, None])) / MAX_LAT_RATE
        clear &= (np.broadcast_to(greedy, headway.shape)[:, None] | ~next_tight[:, None]
                  | (entry_distance[:, None] > self.speed[:, None] * (merge_time + DT)))
        draft = (headway > PASS_MIN_GAP) & (headway < np.where(greedy & self.is_gt3[leader], 110, PASS_RANGE))
        ready = can_pass & ~passing & ~hold & draft & (preferred > self.speed[leader] + PASS_CLOSING_MARGIN)
        for car in np.flatnonzero(ready & np.any(clear, axis=1)):
            if not np.any(clear[car]):
                continue
            side_bias = self.driver_style[car, 1]
            score = side_bias * PASS_OFFSETS - 0.4 * travel[car]
            lane = np.argmax(np.where(clear[car], score, -inf))
            self.target_x[car] = PASS_OFFSETS[lane]
            self.pass_leader[car] = leader[car]
            # Reserve an accepted lane change for other drivers deciding on
            # this tick, including drivers on the other side of start/finish.
            clear[neighbors[:, car], lane] = False
            late_pass[car] |= bool(np.broadcast_to(greedy, headway.shape)[car])

        lane_open = np.any(clear, axis=1)
        # For a pass already in progress, account for traffic in its target lane.
        if np.any(passing):
            target_lane = (self.target_x[passing] > 0).astype(int)
            lane_open[passing] = clear[passing, target_lane]
        return late_pass, can_pass, lane_open

    def _steering_step(self, gaps):
        """Apply rate-limited steering, vetoing merges beside a close body."""
        max_step = MAX_LAT_RATE * DT
        recovering = self.rejoin_pending & (self.spin_until <= self.time)
        rubbing = self.rub_until > self.time
        if np.any(rubbing):
            max_step = np.where(rubbing, SIDE_NUDGE_RATE * DT, max_step)
        if np.any(recovering):
            # Limit the turn angle at a crawl and ease out of steering as the car reaches its line.
            heading_rate = np.minimum(self.speed, REJOIN_SPEED) * REJOIN_HEADING_SLOPE / LANE_WIDTH
            distance = np.abs(self.target_x - self.x)
            settle_rate = np.sqrt(2 * REJOIN_LATERAL_DECEL * distance)
            recovery_rate = np.minimum(REJOIN_STEER_RATE, np.minimum(heading_rate, settle_rate))
            max_step = np.where(recovering, recovery_rate * DT, max_step)
        next_x = np.clip(self.x + np.clip(self.target_x - self.x, -max_step, max_step),
                         -LANE_LIMIT, LANE_LIMIT)
        close = (gaps < MIN_HEADWAY) | (gaps.T < MIN_HEADWAY)
        width = CRASH_WIDTH if self.crashes_enabled and self._grid_is_settling() else LATERAL_OVERLAP
        # Stopping one car's steering can expose another conflict. Recheck
        # until all remaining moves are safe against their actual neighbors.
        while True:
            swept = lateral_overlap(self.x, next_x, width)
            conflicts = close & swept
            separating_car = self.retired | (self.pass_leader >= 0) | self._ghost_rejoin() | rubbing
            if np.any(separating_car):
                # An outward move is safe if it opens an existing overlap
                # continuously. Longitudinal clearance still applies until clear.
                now = self.x[:, None] - self.x
                after = next_x[:, None] - next_x
                separates = (np.abs(now) < width) & (now * after >= 0) & (np.abs(after) > np.abs(now))
                conflicts &= ~(separates & (separating_car[:, None] | separating_car))
            blocked = np.any(conflicts, axis=1) & (next_x != self.x)
            blocked &= ~self.marshal_clearing
            if self.crashes_enabled:
                blocked &= (self.runoff_until <= self.time) | self.retired
            if not np.any(blocked):
                return next_x, swept
            next_x[blocked] = self.x[blocked]

    @staticmethod
    def _limit_headway(advance, room):
        # A follower can use the free space plus its leader's safe movement.
        # Iterate until every link in each queue, including across the line, holds.
        safe = advance
        for _ in range(len(advance)):
            limited = np.minimum(safe, np.min(room + safe[None, :], axis=1))
            if np.array_equal(limited, safe):
                break
            safe = limited
        return safe

    def _prepare_pits(self, y, gaps):
        phase = self.pit_phase
        phase[(phase == PitPhase.MERGE) & (self.x == PIT_MERGE_X)] = PitPhase.RACE
        race = (phase == PitPhase.RACE) & ~self.retired
        stretching = self._plan_fuel(y)
        undercut = (self.traffic_mem > 0.50) & ((self.fuel_frac < 0.20) | (self.tire_wear > 0.74))
        planned = (self.stretch_until != -inf) & ~stretching
        urgent = (self.problem == Problem.PUNCTURE) | self.repair
        self.pit_armed |= race & (urgent | (~stretching & (undercut | planned | (self.fuel_frac < 0.06))))
        entering = (race & self.pit_armed & ~self.rejoin_pending & (self.runoff_until <= self.time)
                    & (y >= PIT_ENTRY) & (y < PIT_SPEED_LINE))
        self.pit_origin[entering] = self.progress[entering] - y[entering] + TRACK_LENGTH
        phase[entering] = PitPhase.ENTRY
        self.pit_armed[entering] = False
        self.pushing[entering] = False
        self.stretch_until[entering] = -inf

        servicing = phase == PitPhase.SERVICE
        self.pit_remaining[servicing] = np.maximum(0, self.pit_remaining[servicing] - DT)
        finished = servicing & (self.pit_remaining <= 1e-9)
        self.pit_remaining[finished] = 0.0
        self.fuel_frac[finished] = 1.0
        fresh = finished & self.pit_fresh_tires
        self.tire_wear[fresh] = 0.0
        self.tire_temp[fresh] = FRESH_TIRE_TEMP
        self.problem[fresh & (self.problem == Problem.PUNCTURE)] = Problem.NONE
        repaired = finished & self.repair
        self.aero[repaired] = 1.0
        self.damage_grip[fresh | repaired] = 1.0
        self.repair[repaired] = False
        for car in np.flatnonzero(repaired):
            self._radio("green", "Suspension Repair Complete", car)
        self.pit_stops[finished] += 1
        phase[finished] = PitPhase.WAIT

        # Stalls are bays off the fast lane. Securing a gap before release
        # also prevents two neighboring crews from releasing simultaneously.
        transit = (phase != PitPhase.RACE) & (phase != PitPhase.SERVICE) & (phase != PitPhase.WAIT)
        for car in np.flatnonzero(phase == PitPhase.WAIT):
            close = (gaps[car] <= MIN_HEADWAY) | (gaps[:, car] <= MIN_HEADWAY + PIT_LIMIT * DT)
            if not np.any(transit & close):
                phase[car] = PitPhase.EXIT
                transit[car] = True

    def _pit_motion(self, speed, braking):
        phase = self.pit_phase
        entry = phase == PitPhase.ENTRY
        to_box = phase == PitPhase.TO_BOX
        exit_lane = phase == PitPhase.EXIT
        parked = (phase == PitPhase.SERVICE) | (phase == PitPhase.WAIT)
        boundary = np.full(len(speed), inf)
        boundary[entry] = self.pit_origin[entry] + PIT_SPEED_LINE - TRACK_LENGTH
        boundary[to_box] = self.pit_origin[to_box] + self.pit_box[to_box]
        boundary[exit_lane] = self.pit_origin[exit_lane] + PIT_EXIT
        room = np.maximum(0, boundary - self.progress)
        target = np.full(len(speed), PIT_LIMIT)
        remaining = np.maximum(0, room - speed * DT)
        effective_decel = 2 * BRAKING_EFFICIENCY * braking
        target[entry] = np.sqrt(PIT_LIMIT**2 + effective_decel[entry] * remaining[entry])
        target[to_box] = np.minimum(PIT_LIMIT, np.sqrt(effective_decel[to_box] * remaining[to_box]))
        target[parked] = 0.0
        x = np.where(parked, PIT_BOX_X, np.where(phase == PitPhase.MERGE, PIT_MERGE_X, PIT_X))
        return target, x, room

    def _finish_pit_boundaries(self, remaining):
        reached = remaining <= 1e-8
        phase = self.pit_phase
        speed_line = reached & (phase == PitPhase.ENTRY)
        arrivals = reached & (phase == PitPhase.TO_BOX)
        exits = reached & (phase == PitPhase.EXIT)
        phase[speed_line] = PitPhase.TO_BOX
        self.speed[speed_line] = np.minimum(self.speed[speed_line], PIT_LIMIT)
        phase[exits] = PitPhase.MERGE
        phase[arrivals] = PitPhase.SERVICE
        self.speed[arrivals] = 0.0
        self.pit_fresh_tires[arrivals] = ((self.tire_wear[arrivals] > 0.42) |
                                          (self.problem[arrivals] == Problem.PUNCTURE))
        crew = np.clip(self.rng.normal(0.0, 0.8, size=np.count_nonzero(arrivals)), -0.8, 2.0)
        service = (FUEL_SERVICE_SECONDS * (1 - self.fuel_frac[arrivals])
                   + TIRE_SERVICE_SECONDS * self.pit_fresh_tires[arrivals]
                   + REPAIR_SECONDS * self.repair[arrivals] + crew)
        self.pit_remaining[arrivals] = self.pit_total[arrivals] = np.maximum(0, service)

    def _update_stints(self, advance, corner, radius, grip):
        usage = PACE_CONSUMPTION[self.pace_mode] * ~self.retired
        distance = advance * self.stint_speed * usage
        self.fuel_frac = np.maximum(0, self.fuel_frac - distance * self.fuel_per_m)
        required = np.where(corner, self.speed**2 / radius, 0.0)
        heat = TIRE_HEAT * required * self.speed
        cool = np.where(corner, 0.0, TIRE_COOL * (self.tire_temp - AMBIENT_TEMP) * self.speed**2)
        self.tire_temp = np.maximum(AMBIENT_TEMP, self.tire_temp + (heat - cool) * DT)
        overload = np.maximum(0, required / np.maximum(grip, 1e-9) - 0.90)
        ballast_wear = 1.0 + 0.0025 * self.ballast_kg
        wear = WEAR_PER_LAP * ballast_wear * distance / TRACK_LENGTH
        wear += TIRE_SCRUB * overload * DT * self.stint_speed * usage
        wear *= self.archetype_factors[:, 1]
        self.tire_wear += wear
        return wear

    def step(self, count: int = 1):
        """Advance by count fixed physics ticks and return the simulation."""
        for _ in range(count):
            self._tick()
        return self

    def _tick(self):
        if not self.entries:
            self.steps += 1
            return
        self._update_incidents()
        y = self.progress % TRACK_LENGTH
        red = self.time < self.suspended_until
        local = self._local_yellow_mask(y)
        wreck_yellow, wreck_ahead = self._wreck_zones(y)
        yellow = local | wreck_yellow | (self.time < self.fcy_until) | red
        initial_speed = self.speed
        initial_x = self.x.copy()
        speed = initial_speed.copy()
        self.speed_override |= speed > self.integrated_speed + 1e-9
        gaps = (y[None, :] - y[:, None]) % TRACK_LENGTH
        np.fill_diagonal(gaps, inf)
        gaps[self.despawned, :] = inf
        gaps[:, self.despawned] = inf
        self._prepare_pits(y, gaps)
        phase = self.pit_phase
        road = phase == PitPhase.RACE
        on_road = road
        race = road & ~self.retired
        on_pit = ~road
        pit_active = np.any(on_pit)
        if pit_active:
            parked = (phase == PitPhase.SERVICE) | (phase == PitPhase.WAIT)
            on_road = road | (phase == PitPhase.ENTRY) | (phase == PitPhase.MERGE)
            pit_flow = on_pit & ~parked
            road_gaps = np.where(on_road[:, None] & on_road[None, :], gaps, inf)
            traffic_gaps = np.where(race[:, None] & race[None, :], gaps, inf)
            gaps = np.where((on_road[:, None] & on_road[None, :]) |
                            (pit_flow[:, None] & pit_flow[None, :]), gaps, inf)
        else:
            road_gaps = gaps
            traffic_gaps = np.where(race[:, None] & race[None, :], gaps, inf)
        segment, ideal = sector_at(y)
        radius = RADII[segment]
        curve = IS_CORNER[segment] & race
        released = ~self.grid_car | (self.progress >= GRID_LANE_HOLD)
        released &= (self.pit_stops == 0) | (self.progress >= self.pit_origin + PIT_EXIT + PIT_EXIT_HOLD)
        released &= self.progress >= self.rejoin_hold_to
        top, acceleration, braking, lateral = self.parameters.T
        tire = tire_scalar(self.tire_temp, self.tire_wear)
        puncture = self.problem == Problem.PUNCTURE
        tire *= np.where(puncture, 0.82, 1.0)
        base_mass = np.where(self.is_gt3, CLASSES["GT3"].base_mass, CLASSES["HY"].base_mass)
        inertia = ballast_scalar(base_mass, self.ballast_kg)
        mass = mass_scalar(self.fuel_frac) * inertia
        top = top * self.aero * (0.97 + 0.03 * np.minimum(tire, 1.0))
        braking = braking * tire * mass * np.where(self.problem == Problem.BRAKE_FADE, 0.80, 1.0)
        tow, dirty_air = self._wake(traffic_gaps)
        self._pace_modes(traffic_gaps, race, curve, dirty_air, yellow)
        grip = lateral * inertia**0.45 * tire * dirty_air * self.damage_grip * PACE_GRIP[self.pace_mode]
        pace_wave = 1.0 + 0.003 * np.sin(self.progress * 2 * np.pi / (0.71 * TRACK_LENGTH) + self.driver_style[:, 3])
        reference_lap = np.where(self.is_gt3, 238.0, 208.0)
        lap_pace = reference_lap / (reference_lap + self.lap_jitter)
        pace_wave *= lap_pace
        top *= lap_pace
        elapsed_in_sector = y - STARTS[segment]
        entry_margin = np.maximum(0, 1 - elapsed_in_sector / 65)
        pace = self.pace[np.arange(len(y)), segment] * pace_wave * (1 - (1 - ENTRY_PACE[segment]) * entry_margin)
        approach = braking_target(y, speed, grip, braking,
                                  self.pace[:, IS_CORNER] * ENTRY_PACE[IS_CORNER] * pace_wave[:, None],
                                  EXIT_BRAKE_MARGIN)
        line = apex_scalar(self.x, ideal, curve)
        effective_radius = radius * line**2
        corner_cap = np.where(curve, np.sqrt(grip * np.where(curve, effective_radius, 0)), inf)
        lateral_gap = np.abs(self.x[:, None] - self.x)
        in_draft = (traffic_gaps > 4) & (traffic_gaps < 35) & (lateral_gap <= 1.15)
        draft = race & np.any(in_draft, axis=1)
        free_speed = np.where(curve | on_pit, top, top * tow * line)
        potential = free_speed / np.sqrt(np.where(draft, PASS_DRAG_MULT, 1.0))
        preferred = np.minimum(np.minimum(potential, corner_cap * pace), approach)
        policy_active = race & released & ~yellow & (self.runoff_until <= self.time) & ~self.rejoin_pending
        greedy, lift, selective_hold, gt3_controlled = self._traffic_protocol(y, segment, traffic_gaps, policy_active)
        late_pass, pass_surface, lane_open = self._plan_steering(
            y, segment, road_gaps, np.where(greedy, potential, preferred), released & race, yellow,
            greedy=greedy, restricted=selective_hold | gt3_controlled)
        self.target_x[gt3_controlled] = 0.85 if self.gt3_policy == "yield" else 0.0
        if not red and np.any(wreck_ahead >= 0):
            self._avoid_wrecks(wreck_ahead, road_gaps, race & ~self._wreck_mask())
        passing = self.pass_leader >= 0
        rows = np.arange(len(y))
        # The existing speed bonus follows the wake as the pass begins.
        # Let it decay after drawing alongside. The added drag reduction
        # still applies only in the specified 4–35 m window.
        passed = np.maximum(self.pass_leader, 0)
        pass_gap = traffic_gaps[rows, passed]
        adjacent_tow = passing & (pass_gap > 4) & (pass_gap < PASS_RANGE) & (lateral_gap[rows, passed] <= 1.15)
        self.pass_tow = np.where(passing, np.maximum(0.04 * adjacent_tow, self.pass_tow * PASS_TOW_DECAY), 0.0)
        tow = np.maximum(tow, 1 + self.pass_tow)
        self.sigma_air = np.where(race & ~yellow, np.where(curve, dirty_air, tow), 1.0)
        free_speed = np.where(curve | on_pit, top, top * tow * line)
        free_speed /= np.sqrt(np.where(passing & draft, PASS_DRAG_MULT, 1.0))
        cruise_ceiling = np.where(passing, np.maximum(free_speed, speed), free_speed)
        target = np.minimum(np.minimum(cruise_ceiling, corner_cap * pace), approach)
        pit_room = inf
        if pit_active:
            pit_target, pit_x, pit_room = self._pit_motion(speed, braking)
            limited_pit = on_pit & (phase != PitPhase.MERGE)
            target[limited_pit] = pit_target[limited_pit]
            self.target_x[on_pit] = pit_x[on_pit]
        runoff = self.runoff_until > self.time
        spinning = self.spin_until > self.time
        recovering = self.rejoin_pending & ~spinning
        self.target_x[runoff] = self.runoff_x[runoff]
        target[runoff] = np.minimum(target[runoff], 22.0)
        target[recovering] = REJOIN_SPEED
        skid_decel = (SPIN_SPEED - REJOIN_SPEED) / SPIN_SECONDS
        target[spinning] = np.minimum(speed[spinning], np.maximum(REJOIN_SPEED, speed[spinning] - skid_decel * DT))
        rubbing = (self.rub_until > self.time) & race & ~runoff & ~self.rejoin_pending
        self.target_x[rubbing] = self.rub_x[rubbing]
        if np.any(self.rejoin_pending):
            self._plan_recovery(road_gaps, on_road, speed, target, spinning)
        pulling_off = self.retired & (self.problem == Problem.TERMINAL_DNF) & (self.x != self.runoff_x)
        target[self.retired] = np.where(pulling_off[self.retired], 12.0, 0.0)
        speed_limit = np.where(puncture, PUNCTURE_SPEED, inf)
        speed_limit = np.minimum(speed_limit, np.where(self.repair, 0.45 * self.parameters[:, 0], inf))
        # An overspeed car first brakes down to the crawl limit using available deceleration.
        speed_limit[recovering] = np.minimum(speed_limit[recovering],
                                             np.maximum(REJOIN_SPEED, speed[recovering] - braking[recovering] * DT))
        flag_limit = 0.0 if red else FCY_SPEED if self.time < self.fcy_until else inf
        caution_limit = np.where(local | wreck_yellow, WRECK_LIMIT, inf)
        target = np.minimum(target, np.minimum(speed_limit, np.minimum(flag_limit, caution_limit)))
        next_x, swept = self._steering_step(gaps)

        body_gaps = np.where(swept, gaps, inf)
        leader = np.argmin(body_gaps, axis=1)
        headway = body_gaps[rows, leader]
        observer = self.tick_observer
        if observer is not None:
            free_target = target.copy()
            gt3_blocked = race & ~self.is_gt3 & self.is_gt3[leader] & (headway <= 95) & ~yellow
        congestion = np.zeros(len(y))
        late_reaction = np.zeros(len(y), dtype=bool)
        # Anticipate queues. The separate hard constraint also covers sudden
        # scrubs, stopped cars, and simultaneously braking chains.
        if np.any(np.isfinite(headway)):
            next_corner = np.min((CORNER_STARTS - y[:, None]) % TRACK_LENGTH, axis=1)
            if self.crashes_enabled:
                reaction_eligible = (race & ~yellow & ~passing & (next_corner <= 110)
                                     & (self.impact_until[rows, leader] <= self.time))
                late_reaction = self._reaction_errors(reaction_eligible, headway, speed - speed[leader])
            build_gap = (race & ~curve & ~greedy & (next_corner <= LOOKAHEAD) & (headway <= 45.0)
                         & (speed > speed[leader] + 2.0) & ~passing & ~lane_open & ~yellow & ~late_reaction)
            target_gap = np.where(build_gap, 16.0, MIN_HEADWAY + speed * self.driver_style[:, 2])
            # The released grid can accelerate in formation with its existing
            # spacing. The regular following buffer applies once lanes open.
            target_gap[self.grid_car & (self.progress < GRID_LANE_HOLD)] = MIN_HEADWAY + 0.8
            room = headway - target_gap
            gap_target = np.maximum(speed[leader], speed - 1.2 - 1.8 * np.clip((45 - headway) / 29, 0, 1))
            target = np.where(build_gap, np.minimum(target, gap_target), target)
            follow = np.full(len(y), inf)
            # Steering and race-control constraints are separate from
            # following. On a passing surface, only brake for a blocked exit.
            near = np.where(pass_surface, (headway <= PASS_FORWARD_CLEARANCE) & ~lane_open, headway <= 95)
            follow[near] = np.where(
                room[near] >= 0,
                np.sqrt(speed[leader[near]]**2 + 2 * braking[near] * np.maximum(0, room[near])),
                np.maximum(0, speed[leader[near]] + room[near] / 0.65),
            )
            congestion = np.clip((target - follow) / np.maximum(1.0, 0.15 * target), 0.0, 1.0) * race
            target = np.where(late_reaction, target, np.minimum(target, follow))
            yielding = pass_surface & ~passing & ~lane_open & (headway <= PASS_RANGE)
            target[yielding] = np.minimum(target[yielding], np.maximum(0, speed[leader[yielding]] - 0.5))
        self.traffic_mem += TRAFFIC_ALPHA * (congestion - self.traffic_mem)
        after_corner = ~IS_CORNER[segment] & IS_CORNER[segment - 1]
        launch_window = np.where(after_corner, np.maximum(0, 1 - elapsed_in_sector / 240), 0.0)
        exit_priority = np.where(EXIT_PRIORITY[segment - 1], 0.02, 0.0)
        launch = 1 + launch_window * (self.archetype_factors[:, 0] - 1 + exit_priority)
        reset_power = np.where(self.problem == Problem.HYBRID_RESET, 0.75, 1.0)
        power = (acceleration * mass * launch * PACE_POWER[self.pace_mode] * reset_power
                 * (1 - (speed / free_speed)**2))
        reacting = self.grid_car & (self.progress < GRID_LANE_HOLD) & (self.time < self.launch_delay)
        backing = (self.reverse_left > 0) | (self.reverse_speed > 0)
        power[recovering] = np.minimum(power[recovering], REJOIN_ACCEL)
        power[reacting | backing] = 0.0
        self.throttle = np.clip((target - speed) / np.maximum(power * DT, 0.10), 0, 1)
        self.throttle[reacting] = 0.0
        self.throttle[self.retired | spinning] = 0.0
        throttle_limit = np.where(lift, SELECTIVE_LIFT_THROTTLE, 1.0)
        if self.gt3_policy == "yield":
            throttle_limit[gt3_controlled] = 0.85
        self.throttle *= throttle_limit
        change = np.clip(target - speed, -braking * DT, np.maximum(0, power) * DT)
        change = np.where(change > 0, change * throttle_limit, change)
        # A sustained lift also sheds speed through drag before normal braking starts.
        lift_accel = np.minimum(-0.35, SELECTIVE_LIFT_THROTTLE * power[lift] - 1.7)
        change[lift] = np.minimum(change[lift], lift_accel * DT)
        # Leaving a tow takes away power advantage, not the driver's momentum.
        coasting = passing & (power < 0)
        change[coasting] = np.minimum(change[coasting], power[coasting] * DT)
        next_speed = np.minimum(speed + change, speed_limit)
        if red:
            next_speed = np.minimum(next_speed, np.maximum(0.0, speed - braking * DT))
        next_speed[self.retired & ~pulling_off] = 0.0
        if observer is not None:
            free_change = np.clip(free_target - speed, -braking * DT, np.maximum(0, power) * DT)
            free_change[coasting] = np.minimum(free_change[coasting], power[coasting] * DT)
            free_speed_step = np.minimum(speed + free_change, speed_limit)
            free_advance = 0.5 * (np.minimum(speed, speed_limit) + free_speed_step) * DT

        over_limit = curve & (next_speed**2 / effective_radius > grip + 1e-10)
        lost_grip = over_limit & (late_pass | self.speed_override) & ~runoff & ~yellow & ~self.rejoin_pending
        if np.any(lost_grip):
            outside = -DIRECTIONS[segment[lost_grip]]
            self.target_x[lost_grip] = np.clip(self.x[lost_grip] + outside, -LANE_LIMIT, LANE_LIMIT)
            self.pushing[lost_grip] = True
            next_x, swept = self._steering_step(gaps)
            body_gaps = np.where(swept, gaps, inf)
        speed[lost_grip] *= TRACTION_SCRUB
        next_speed[lost_grip] *= TRACTION_SCRUB
        self.speed_override &= next_speed > target + 1e-9
        self.warnings += lost_grip
        self.overshoots += int(np.count_nonzero(lost_grip))

        advance = np.minimum(0.5 * (np.minimum(speed, speed_limit) + next_speed) * DT, pit_room)
        room = np.maximum(0, body_gaps - MIN_HEADWAY - 1e-9)
        if self.crashes_enabled and not red:
            # The opening pack follows its cooperative clearance before
            # measuring contact, so a rejected move cannot start a pileup.
            contact_advance = advance
            if self._grid_is_settling() or np.any(wreck_yellow):
                contact_room = np.where((late_reaction & (self.reaction_until > self.time))[:, None], inf, room)
                contact_advance = self._limit_headway(advance, contact_room)
            before_contact_x = self.x.copy()
            self._check_crashes(road_gaps, next_x, contact_advance, next_speed, speed)
            shifted = self.x != before_contact_x
            if np.any(shifted):
                next_x[shifted] = self.x[shifted]
                width = CRASH_WIDTH if self._grid_is_settling() else LATERAL_OVERLAP
                body_gaps = np.where(lateral_overlap(self.x, next_x, width), gaps, inf)
                room = np.maximum(0, body_gaps - MIN_HEADWAY - 1e-9)
            if self.time < self.suspended_until:
                next_speed = np.minimum(next_speed, np.maximum(0.0, speed - braking * DT))
            elif self.time < self.fcy_until:
                # The flag can come out mid-tick. Uninvolved drivers still
                # need to brake from their current speed to meet the target.
                next_speed = np.minimum(next_speed, np.maximum(FCY_SPEED, speed - braking * DT))
            advance = np.minimum(advance, 0.5 * (np.minimum(speed, speed_limit) + next_speed) * DT)
        advance[self.retired & ~pulling_off] = 0.0
        next_speed[self.retired & ~pulling_off] = 0.0
        room[late_reaction & (self.reaction_until > self.time)] = inf
        if np.any(yellow) or self.time < self.fcy_until or self.time < self.suspended_until:
            # Keep longitudinal order under neutralization even across lanes.
            # Rolling race traffic can pass a disabled car under caution.
            controlled = race & ~self.retired & ~self._wreck_mask() & (
                yellow | (self.time < self.fcy_until) | (self.time < self.suspended_until))
            order_room = np.where(controlled[:, None] & controlled & (road_gaps <= 100),
                                  np.maximum(0, road_gaps - 1e-6), inf)
            room = np.minimum(room, order_room)
        safe = self._limit_headway(advance, room)
        self.speed = np.where(safe < advance, np.minimum(next_speed, safe / DT), next_speed)
        self.speed[self.retired & (next_x == self.runoff_x)] = 0.0
        recovering = self.rejoin_pending & (self.spin_until <= self.time)
        lateral_limit = safe[recovering] * REJOIN_HEADING_SLOPE / LANE_WIDTH
        next_x[recovering] = self.x[recovering] + np.clip(next_x[recovering] - self.x[recovering],
                                                         -lateral_limit, lateral_limit)
        merging = recovering & self.rejoin_merging & (np.abs(next_x) < np.abs(self.x))
        starting = merging & (self.no_collision_until == -inf)
        self.no_collision_until[starting] = self.time + REJOIN_GHOST_SECONDS
        aligned = np.abs(next_x - self.x) * LANE_WIDTH <= REJOIN_ALIGNED_SLOPE * safe
        joined = (recovering & self.rejoin_merging & (np.abs(next_x) <= REJOIN_EDGE + 1e-9)
                  & (safe > 1e-9) & aligned)
        self.rejoin_pending[joined] = self.rejoin_merging[joined] = False
        self.rejoin_hold_to[joined] = self.progress[joined] + safe[joined] + REJOIN_EDGE_HOLD
        if np.any(backing):
            self._reverse_step(road_gaps, next_x, safe)
        self.progress += safe
        self._time_laps(safe)
        self.vx = (next_x - self.x) / DT
        self.x = next_x
        self.marshal_clearing &= self.x != self.runoff_x
        if pit_active:
            limited = (phase == PitPhase.TO_BOX) | (phase == PitPhase.EXIT)
            self.speed[limited] = np.minimum(self.speed[limited], PIT_LIMIT)
        wear = self._update_stints(np.abs(safe) if np.any(backing) else safe, curve, effective_radius, grip)
        if pit_active:
            self._finish_pit_boundaries(pit_room - safe)
        self._despawn_stationary(safe, initial_x)
        self.decel = np.maximum(0.0, (initial_speed - self.speed) / DT)
        self.integrated_speed = self.speed.copy()
        if observer is not None:
            gt3_blocked &= ~lost_grip & ~runoff & ~spinning & ~recovering & ~self.retired & (self.time >= self.fcy_until)
            # Equivalent seconds of distance lost this tick against the same
            # car's target before the following and hard-headway constraints.
            lost_distance = np.where(gt3_blocked, np.maximum(0, free_advance - safe), 0.0)
            delay = DT * lost_distance / np.maximum(free_advance, DT)
            observer(self, safe, delay, wear)
        self.steps += 1

    def _time_laps(self, advance):
        # Start each clock as its car reaches start/finish; count only full laps.
        distance = self.progress - self.timing_line
        entering = (distance >= 0) & np.isnan(self.timed_from) & (advance > 0)
        self.timed_from[entering] = self.time + DT * (1 - distance[entering] / advance[entering])
        completed = (distance // TRACK_LENGTH).astype(int)
        crossed = (completed > self.laps) & (advance > 0)
        if np.any(crossed):
            time = self.time + DT * (1 - (distance[crossed] % TRACK_LENGTH) / advance[crossed])
            elapsed = time - self.timed_from[crossed]
            self.last_lap[crossed] = elapsed - self.lap_times[crossed]
            self.lap_times[crossed] = elapsed
            self.laps[crossed] = completed[crossed]
            self.lap_jitter[crossed] = self.rng.normal(0.0, 0.15, np.count_nonzero(crossed))

    def lead_lap_progress(self, running_hy=None):
        if running_hy is None:
            running_hy = np.flatnonzero(~self.retired[:self.hypercars])
            running_hy = running_hy[np.argsort(-self.progress[running_hy])]
        lead_lap_hy = running_hy
        if running_hy.size:
            lead_lap_hy = running_hy[np.isfinite(self.timed_from[running_hy]) &
                                     (self.progress[running_hy[0]] - self.progress[running_hy] < TRACK_LENGTH)]
        return self.progress[lead_lap_hy]

    def snapshot(self) -> dict:
        """Return metrics and fleet data with each class ordered by race progress."""
        order = np.lexsort((-self.progress, self.retired))
        hy_order = order[order < self.hypercars]
        gt_order = order[order >= self.hypercars]
        running_hy = hy_order[~self.retired[hy_order]]
        lead_lap = self.lead_lap_progress(running_hy)
        gaps = -np.diff(lead_lap)
        live = order[~self.retired[order]]
        y = self.progress % TRACK_LENGTH
        tire = tire_scalar(self.tire_temp, self.tire_wear) * self.damage_grip
        tire *= np.where(self.problem == Problem.PUNCTURE, 0.82, 1.0)
        laps = int(np.sum(self.laps[:self.hypercars]))
        cars = []
        for class_order in (hy_order, gt_order):
            for rank, i in enumerate(class_order, start=1):
                entry = self.entries[i]
                cars.append({
                    "id": entry.id, "class": entry.category, "model": entry.model,
                    "number": entry.number, "color": entry.color, "accent": entry.accent,
                    "rank": rank, "x": float(self.x[i]), "target_x": float(self.target_x[i]), "y": float(y[i]),
                    "vx": float(self.vx[i]), "decel": float(self.decel[i]), "sigma_air": float(self.sigma_air[i]),
                    "v": float(max(self.speed[i], self.reverse_speed[i])),
                    "throttle": float(self.throttle[i]), "laps": int(self.laps[i]),
                    "last_lap": float(self.last_lap[i]) if self.laps[i] else None,
                    "gap": max(0.0, float(self.progress[class_order[0]] - self.progress[i])),
                    "tire": float(tire[i]), "track_limits_warnings": int(self.warnings[i]),
                    "tire_grip": float(tire[i]), "tire_temp": float(self.tire_temp[i]),
                    "tire_wear": float(self.tire_wear[i]), "fuel_frac": float(self.fuel_frac[i]),
                    "traffic_mem": float(self.traffic_mem[i]), "pit_armed": bool(self.pit_armed[i]),
                    "pit_phase": PitPhase(self.despawn_pit_phase[i] if self.despawned[i] else self.pit_phase[i]).name.lower(),
                    "pit_box": float(self.pit_box[i]),
                    "pit_remaining": float(self.pit_remaining[i]), "pit_total": float(self.pit_total[i]),
                    "pit_fresh_tires": bool(self.pit_fresh_tires[i]), "pit_stops": int(self.pit_stops[i]),
                    "pace_mode": PaceMode(self.pace_mode[i]).name, "ballast_kg": float(self.ballast_kg[i]),
                    "problem": Problem(self.problem[i]).name,
                    "repair_pending": bool(self.repair[i]), "dnf": bool(self.retired[i]),
                    "despawned": bool(self.despawned[i]),
                    "spin_remaining": max(0.0, float(self.spin_until[i] - self.time)),
                    "rejoin_state": ("reversing" if self.reverse_speed[i] > 0 else "merging" if self.rejoin_merging[i] else "waiting"
                                     if self.rejoin_pending[i] and self.spin_until[i] <= self.time else None),
                    "no_collision_timer": max(0.0, float(self.no_collision_until[i] - self.time)),
                })
        return {
            "time": self.time, "seed": self.active_seed, "generation": self.generation, "hypercars": self.hypercars,
            "stint_speed": self.stint_speed, "hypercar_policy": self.hypercar_policy, "gt3_policy": self.gt3_policy,
            "leader_id": self.entries[live[0]].id if live.size else None,
            "crashes_enabled": self.crashes_enabled, "problems_enabled": self.problems_enabled,
            "fcy_remaining": max(0.0, self.fcy_until - self.time),
            "suspension_remaining": max(0.0, self.suspended_until - self.time),
            "wreck_yellows": [
                {"car_id": self.entries[i].id, "y": float(y[i]), "upstream": WRECK_UPSTREAM,
                 "downstream": WRECK_DOWNSTREAM, "limit": WRECK_LIMIT}
                for i in np.flatnonzero(self._wreck_mask())
            ],
            "local_yellows": [{"y": float(at), "remaining": until - self.time} for at, until in self.local_yellows
                              if until > self.time],
            "incidents": list(self.incidents),
            "gt3": self.gt3, "gap_std": float(np.std(gaps)) if gaps.size >= 2 else None,
            "gap_sample_cars": int(lead_lap.size),
            "p1_p2_gap": float(self.progress[running_hy[0]] - self.progress[running_hy[1]]) if running_hy.size > 1 else 0.0,
            "avg_hy_lap": float(np.sum(self.lap_times[:self.hypercars]) / laps) if laps else None,
            "overshoots": self.overshoots, "cars": cars,
        }
