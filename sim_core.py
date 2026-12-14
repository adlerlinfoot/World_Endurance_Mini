"""Fixed-step, deterministic multi-class traffic model for Circuit de la Sarthe.

Positions are car reference points in metres. Internally, distance is unwrapped
for ordering and timing. All traffic rules use modular distance on the circuit.
"""

from dataclasses import dataclass
from enum import IntEnum
from math import inf, sqrt

import numpy as np

TRACK_LENGTH = 13_626.0
DT = 0.05
CAR_SCALE = 0.75
CAR_LENGTH = round(4.8 * CAR_SCALE, 2)
CAR_WIDTH = 2.0 * CAR_SCALE
MIN_HEADWAY = 7.0
LATERAL_OVERLAP = 0.72
PASS_CLEARANCE = 0.75
PASS_RANGE = 28.0
PASS_REAR_CLEARANCE = 10.0
PASS_FORWARD_CLEARANCE = 22.0
PASS_OFFSETS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
LANE_WIDTH = CAR_WIDTH / LATERAL_OVERLAP
ON_TRACK_LIMIT = 1.15
LANE_LIMIT = 2.0
MAX_LAT_RATE = 2.2
WAKE_LATERAL_RANGE = 1.0
DIRTY_AIR_GRIP = 0.92
LOOKAHEAD = 175.0
BRAKING_EFFICIENCY = 0.92
WAKE_LENGTH = 45.0
GRID_ROW_SPACING = 14.0
GRID_STAGGER = 3.0
GRID_SPEED = 18.0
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
PIT_STALLS = (*range(40, 361, 10), *range(45, 360, 10))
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


class PitPhase(IntEnum):
    RACE = 0
    ENTRY = 1
    TO_BOX = 2
    SERVICE = 3
    WAIT = 4
    EXIT = 5
    MERGE = 6


def lateral_overlap(x, next_x=None):
    """Pairs with overlapping bodies now or at any point in a steering step."""
    start = x[:, None] - x[None, :]
    if next_x is None:
        return np.abs(start) < LATERAL_OVERLAP
    end = next_x[:, None] - next_x[None, :]
    return (np.minimum(start, end) < LATERAL_OVERLAP) & (np.maximum(start, end) > -LATERAL_OVERLAP)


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
    Segment(0, 760, "Main Pit Straight & Dunlop Approach"),
    Segment(760, 1005, "Dunlop Chicane", 75, LEFT,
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
    Segment(13194, 13626, "Ford Chicanes onto Main Straight", 68, LEFT, (
        (0, 0.65), (0.17, -0.7), (0.29, 0.65), (0.51, -0.65),
        (0.66, 0.65), (1, -0.25),
    )),
)
ENDS = np.array([segment.end for segment in SEGMENTS])
STARTS = np.array([segment.start for segment in SEGMENTS])
RADII = np.array([segment.radius for segment in SEGMENTS])
DIRECTIONS = np.array([segment.direction for segment in SEGMENTS])
IS_CORNER = np.isfinite(RADII)
CORNER_STARTS = STARTS[IS_CORNER]
CORNER_RADII = RADII[IS_CORNER]
PORSCHE_START = next(s.start for s in SEGMENTS if s.name == "Porsche Curves")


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


CLASSES = {
    # Race targets leave margin below the traction threshold through the
    # modeled corner complexes. The fast Porsche sweepers carry more speed.
    "HY": CarClass(95.0, 10.5, 28.0, 27.5, 0.833, 0.958, 13.5),
    "GT3": CarClass(80.5, 7.2, 19.5, 19.0, 0.933, 0.937, 15.5),
}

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


def mass_scalar(fuel_frac):
    return 1.0 - 0.015 * np.clip(fuel_frac, 0, 1)


def air_scalars(gap, in_line):
    """Straight tow and corner grip for the closest eligible leader."""
    return (
        np.where((gap > 8.0) & (gap <= WAKE_LENGTH) & in_line, 1.04, 1.0),
        np.where(gap <= 25.0, DIRTY_AIR_GRIP, 1.0),
    )


def braking_target(y, speed, grip, braking, pace=1.0):
    """Kinematic speed envelope using the distance needed for each corner."""
    distance = (CORNER_STARTS - y[:, None]) % TRACK_LENGTH
    corner_speed_sq = grip[:, None] * CORNER_RADII * np.square(pace)
    twice_decel = 2 * BRAKING_EFFICIENCY * braking[:, None]
    brake_distance = np.divide(
        np.maximum(0.0, speed[:, None]**2 - corner_speed_sq), twice_decel,
        out=np.zeros_like(distance), where=twice_decel > 0,
    )
    # Account for motion during the current tick when testing the entry.
    remaining = np.maximum(0.0, distance - speed[:, None] * DT)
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

    def __init__(self, hypercars: int = 12, gt3: int = 16, seed: int = 42, stint_speed: int = 1):
        self.seed = seed
        self.set_stint_speed(stint_speed)
        self.reset(hypercars, gt3)

    def set_stint_speed(self, speed: int):
        if type(speed) is not int or speed not in (1, 4):
            raise ValueError("Stint speed must be 1 or 4.")
        self.stint_speed = speed

    def reset(self, hypercars: int | None = None, gt3: int | None = None):
        hypercars = self.hypercars if hypercars is None else hypercars
        gt3 = self.gt3 if gt3 is None else gt3
        if type(hypercars) is not int or not 0 <= hypercars <= 24:
            raise ValueError("Hypercar count must be an integer from 0 to 24.")
        self._validate_gt3(gt3)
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
        self.sigma_air = np.empty(0)
        self.pass_leader = np.empty(0, dtype=int)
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
        self.pit_rng = np.random.default_rng([self.seed, 24])
        for slot in range(hypercars):
            self._add_grid_car("HY", slot, first_row=0)
        self.set_gt3_count(gt3)

    @property
    def time(self) -> float:
        return round(self.steps * DT, 5)

    @staticmethod
    def _validate_gt3(count):
        if type(count) is not int or not 0 <= count <= 30:
            raise ValueError("LMGT3 count must be an integer from 0 to 30.")

    def _add_grid_car(self, category, slot, first_row):
        row, side = divmod(slot, 2)
        progress = -(first_row + row) * GRID_ROW_SPACING - side * GRID_STAGGER
        self._add_car(category, slot, progress, grid_x=(-1.0, 1.0)[side])

    def _add_car(self, category, slot, progress, *, grid_x=None):
        roster = LIVERIES[category]
        model, number, color, accent = roster[slot % len(roster)]
        if slot >= len(roster):
            number = str((100 if category == "HY" else 200) + slot)
        self.entries.append(Entry(f"{category}-{slot + 1}", category, model, number, color, accent))
        spec = CLASSES[category]
        # Each grid slot gets its own seeded micro-variation. Injecting traffic
        # cannot perturb the Hypercar parameters or reroll existing cars.
        rng = np.random.default_rng([self.seed, category == "GT3", slot])
        params = np.array([spec.top_speed, spec.acceleration, spec.braking, spec.lateral_grip])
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
            speed = min(61.0, 0.92 * params[0], pace[index] * sqrt(params[3] * RADII[index]))
            speed = min(speed, braking_target(np.array([progress % TRACK_LENGTH]), np.array([speed]),
                                              params[3:4], params[2:3] * 0.985,
                                              pace[IS_CORNER])[0])
        else:
            x, speed = grid_x, GRID_SPEED
        self.progress = np.append(self.progress, progress)
        self.grid_car = np.append(self.grid_car, grid_x is not None)
        timing_line = 0.0 if grid_x is not None else np.ceil(progress / TRACK_LENGTH) * TRACK_LENGTH
        self.timing_line = np.append(self.timing_line, timing_line)
        self.timed_from = np.append(self.timed_from, self.time if progress == timing_line else np.nan)
        self.x = np.append(self.x, x)
        self.target_x = np.append(self.target_x, x)
        self.vx = np.append(self.vx, 0.0)
        self.decel = np.append(self.decel, 0.0)
        self.sigma_air = np.append(self.sigma_air, 1.0)
        self.pass_leader = np.append(self.pass_leader, -1)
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
                          "x", "target_x", "vx", "decel", "sigma_air", "pass_leader", "pushing", "speed",
                          "integrated_speed", "speed_override", "warnings", "laps",
                          "lap_times", "last_lap", "parameters", "pace", "driver_style", "fuel_frac",
                          "fuel_per_m", "tire_wear", "tire_temp", "traffic_mem", "pit_armed",
                          "pit_phase", "pit_origin", "pit_box", "pit_remaining", "pit_total",
                          "pit_fresh_tires", "pit_stops"):
                setattr(self, field, getattr(self, field)[:end])
            self.pass_leader[self.pass_leader >= end] = -1
        elif not self.steps:
            first_gt3_row = (self.hypercars + 1) // 2
            for slot in range(self.gt3, count):
                self._add_grid_car("GT3", slot, first_row=first_gt3_row)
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
                occupied = np.abs(self.x - x) < PASS_CLEARANCE
                if not np.any(occupied & ((separation < 24) | (separation > TRACK_LENGTH - 24))):
                    break
                progress += 27.0
            progress = anchor - (anchor - progress) % TRACK_LENGTH
            self._add_car("GT3", slot, progress)

    def _wake(self, gaps):
        offsets = np.abs(self.x[None, :] - self.x[:, None])
        nearby = np.where((offsets <= WAKE_LATERAL_RANGE) & (gaps > 0), gaps, inf)
        leader = np.argmin(nearby, axis=1)
        rows = np.arange(len(self.x))
        return air_scalars(nearby[rows, leader], offsets[rows, leader] < LATERAL_OVERLAP)

    def _plan_steering(self, y, segment, gaps, preferred, released):
        rows = np.arange(len(self.x))
        next_segment = (segment + 1) % len(SEGMENTS)
        next_entry = LINE_ENTRY[next_segment]
        entry_distance = (STARTS[next_segment] - y) % TRACK_LENGTH
        entry_time = np.abs(self.x - next_entry) / MAX_LAT_RATE + DT
        lining_up = IS_CORNER[next_segment] & (entry_distance <= self.speed * entry_time)

        _, racing_target = sector_at(y + self.speed * DT)
        self.pushing &= np.abs(self.target_x - self.x) > 1e-9
        can_pass = released & ~IS_CORNER[segment] & ~lining_up & ~self.pushing
        can_pass &= np.abs(self.x) <= ON_TRACK_LIMIT
        pass_gap = gaps[rows, np.maximum(self.pass_leader, 0)]
        active_pass = (self.pass_leader >= 0) & (
            (pass_gap <= 75) | (pass_gap > TRACK_LENGTH - PASS_REAR_CLEARANCE)
        )
        late_pass = active_pass & IS_CORNER[segment]
        passing = can_pass & active_pass
        self.pass_leader[~passing] = -1
        self.target_x = np.where(self.pushing | passing, self.target_x,
                                 np.where(released, racing_target, self.x))

        obstructions = np.where(lateral_overlap(self.x), gaps, inf)
        leader = np.argmin(obstructions, axis=1)
        blocked = obstructions[rows, leader] < PASS_RANGE
        for car in np.flatnonzero(can_pass & ~passing & blocked):
            row = gaps[car]
            neighbors = np.isfinite(row) & (
                (row <= PASS_FORWARD_CLEARANCE) | (row >= TRACK_LENGTH - PASS_REAR_CLEARANCE)
            )
            close_to_offset = np.abs(PASS_OFFSETS[:, None] - self.x[None, :]) < PASS_CLEARANCE
            clear = ~np.any(close_to_offset & neighbors, axis=1)
            front_gaps = np.where(close_to_offset, row, inf)
            front = np.argmin(front_gaps, axis=1)
            speed_limit = np.where(front_gaps[np.arange(len(PASS_OFFSETS)), front] < PASS_RANGE,
                                   self.speed[front], inf)
            usable_speed = np.minimum(preferred[car], speed_limit)
            lateral_travel = np.abs(PASS_OFFSETS - self.x[car])
            if IS_CORNER[next_segment[car]]:
                # Leave enough room to move out and get back onto the next entry.
                merge_time = (lateral_travel + np.abs(PASS_OFFSETS - next_entry[car])) / MAX_LAT_RATE
                clear &= entry_distance[car] > self.speed[car] * (merge_time + DT)
            margin, side_bias = self.driver_style[car, :2]
            options = np.flatnonzero(clear & (usable_speed > self.speed[leader[car]] + margin))
            if options.size:
                scores = usable_speed[options] - 0.4 * lateral_travel[options] + side_bias * PASS_OFFSETS[options]
                best = options[np.argmax(scores)]
                self.target_x[car] = PASS_OFFSETS[best]
                self.pass_leader[car] = leader[car]

        return late_pass

    def _steering_step(self, gaps):
        """Apply rate-limited steering, vetoing merges beside a close body."""
        max_step = MAX_LAT_RATE * DT
        next_x = np.clip(self.x + np.clip(self.target_x - self.x, -max_step, max_step),
                         -LANE_LIMIT, LANE_LIMIT)
        close = (gaps < MIN_HEADWAY) | (gaps.T < MIN_HEADWAY)
        # Stopping one car's steering can expose another conflict. Recheck
        # until all remaining moves are safe against their actual neighbors.
        while True:
            swept = lateral_overlap(self.x, next_x)
            blocked = np.any(close & swept, axis=1) & (next_x != self.x)
            if not np.any(blocked):
                return next_x, swept
            next_x[blocked] = self.x[blocked]

    def _prepare_pits(self, y, gaps):
        phase = self.pit_phase
        phase[(phase == PitPhase.MERGE) & (self.x == PIT_MERGE_X)] = PitPhase.RACE
        race = phase == PitPhase.RACE
        undercut = (self.traffic_mem > 0.50) & ((self.fuel_frac < 0.20) | (self.tire_wear > 0.74))
        self.pit_armed |= race & (undercut | (self.fuel_frac < 0.06))
        entering = race & self.pit_armed & (y >= PIT_ENTRY) & (y < PIT_SPEED_LINE)
        self.pit_origin[entering] = self.progress[entering] - y[entering] + TRACK_LENGTH
        phase[entering] = PitPhase.ENTRY
        self.pit_armed[entering] = False
        self.pushing[entering] = False

        servicing = phase == PitPhase.SERVICE
        self.pit_remaining[servicing] = np.maximum(0, self.pit_remaining[servicing] - DT)
        finished = servicing & (self.pit_remaining <= 1e-9)
        self.pit_remaining[finished] = 0.0
        self.fuel_frac[finished] = 1.0
        fresh = finished & self.pit_fresh_tires
        self.tire_wear[fresh] = 0.0
        self.tire_temp[fresh] = FRESH_TIRE_TEMP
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
        self.pit_fresh_tires[arrivals] = self.tire_wear[arrivals] > 0.42
        crew = np.clip(self.pit_rng.normal(0.0, 0.5, size=np.count_nonzero(arrivals)), -0.8, 2.0)
        service = (FUEL_SERVICE_SECONDS * (1 - self.fuel_frac[arrivals])
                   + TIRE_SERVICE_SECONDS * self.pit_fresh_tires[arrivals] + crew)
        self.pit_remaining[arrivals] = self.pit_total[arrivals] = np.maximum(0, service)

    def _update_stints(self, advance, corner, radius, grip):
        distance = advance * self.stint_speed
        self.fuel_frac = np.maximum(0, self.fuel_frac - distance * self.fuel_per_m)
        required = np.where(corner, self.speed**2 / radius, 0.0)
        heat = TIRE_HEAT * required * self.speed
        cool = np.where(corner, 0.0, TIRE_COOL * (self.tire_temp - AMBIENT_TEMP) * self.speed**2)
        self.tire_temp = np.maximum(AMBIENT_TEMP, self.tire_temp + (heat - cool) * DT)
        overload = np.maximum(0, required / np.maximum(grip, 1e-9) - 0.90)
        self.tire_wear += WEAR_PER_LAP * distance / TRACK_LENGTH + TIRE_SCRUB * overload * DT * self.stint_speed

    def step(self, count: int = 1):
        """Advance by count fixed physics ticks and return the simulation."""
        for _ in range(count):
            self._tick()
        return self

    def _tick(self):
        if not self.entries:
            self.steps += 1
            return
        y = self.progress % TRACK_LENGTH
        initial_speed = self.speed
        speed = initial_speed.copy()
        self.speed_override |= speed > self.integrated_speed + 1e-9
        gaps = (y[None, :] - y[:, None]) % TRACK_LENGTH
        np.fill_diagonal(gaps, inf)
        self._prepare_pits(y, gaps)
        phase = self.pit_phase
        race = phase == PitPhase.RACE
        on_pit = ~race
        pit_active = np.any(on_pit)
        if pit_active:
            parked = (phase == PitPhase.SERVICE) | (phase == PitPhase.WAIT)
            on_road = race | (phase == PitPhase.ENTRY) | (phase == PitPhase.MERGE)
            pit_flow = on_pit & ~parked
            road_gaps = np.where(on_road[:, None] & on_road[None, :], gaps, inf)
            traffic_gaps = np.where(race[:, None] & race[None, :], gaps, inf)
            gaps = np.where((on_road[:, None] & on_road[None, :]) |
                            (pit_flow[:, None] & pit_flow[None, :]), gaps, inf)
        else:
            road_gaps = traffic_gaps = gaps
        segment, ideal = sector_at(y)
        radius = RADII[segment]
        curve = IS_CORNER[segment] & race
        released = ~self.grid_car | (self.progress >= GRID_LANE_HOLD)
        released &= (self.pit_stops == 0) | (self.progress >= self.pit_origin + PIT_EXIT + PIT_EXIT_HOLD)
        top, acceleration, braking, lateral = self.parameters.T
        tire = tire_scalar(self.tire_temp, self.tire_wear)
        mass = mass_scalar(self.fuel_frac)
        top = top * (0.97 + 0.03 * np.minimum(tire, 1.0))
        braking = braking * tire * mass
        tow, dirty_air = self._wake(traffic_gaps)
        self.sigma_air = np.where(race, np.where(curve, dirty_air, tow), 1.0)
        grip = lateral * tire * dirty_air
        pace_wave = 1.0 + 0.003 * np.sin(self.progress * 2 * np.pi / (0.71 * TRACK_LENGTH) + self.driver_style[:, 3])
        pace = self.pace[np.arange(len(y)), segment] * pace_wave
        approach = braking_target(y, speed, grip, braking, self.pace[:, IS_CORNER] * pace_wave[:, None])
        line = apex_scalar(self.x, ideal, curve)
        effective_radius = radius * line**2
        corner_cap = np.where(curve, np.sqrt(grip * np.where(curve, effective_radius, 0)), inf)
        free_speed = np.where(curve | on_pit, top, top * tow * line)
        target = np.minimum(np.minimum(free_speed, corner_cap * pace), approach)
        late_pass = self._plan_steering(y, segment, road_gaps, target, released & race)
        pit_room = inf
        if pit_active:
            pit_target, pit_x, pit_room = self._pit_motion(speed, braking)
            target[on_pit] = pit_target[on_pit]
            self.target_x[on_pit] = pit_x[on_pit]
        next_x, swept = self._steering_step(gaps)
        target = np.where(self.grid_car & (self.progress < 0), np.minimum(target, GRID_SPEED), target)

        rows = np.arange(len(y))
        body_gaps = np.where(swept, gaps, inf)
        leader = np.argmin(body_gaps, axis=1)
        headway = body_gaps[rows, leader]
        congestion = np.zeros(len(y))
        # Anticipate queues. The separate hard constraint also covers sudden
        # scrubs, stopped cars, and simultaneously braking chains.
        if np.any(np.isfinite(headway)):
            room = headway - MIN_HEADWAY - speed * self.driver_style[:, 2]
            follow = np.full(len(y), inf)
            near = headway <= 95
            follow[near] = np.where(
                room[near] >= 0,
                np.sqrt(speed[leader[near]]**2 + 2 * braking[near] * np.maximum(0, room[near])),
                np.maximum(0, speed[leader[near]] + room[near] / 0.65),
            )
            congestion = np.clip((target - follow) / np.maximum(1.0, 0.15 * target), 0.0, 1.0) * race
            target = np.minimum(target, follow)
        self.traffic_mem += TRAFFIC_ALPHA * (congestion - self.traffic_mem)
        power = acceleration * mass * np.maximum(0, 1 - (speed / free_speed)**2)
        change = np.clip(target - speed, -braking * DT, power * DT)
        next_speed = speed + change

        over_limit = curve & (next_speed**2 / effective_radius > grip + 1e-10)
        lost_grip = over_limit & (late_pass | self.speed_override)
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

        advance = np.minimum(0.5 * (speed + next_speed) * DT, pit_room)
        room = np.maximum(0, body_gaps - MIN_HEADWAY - 1e-9)
        safe = advance
        # For each pair whose boxes overlap laterally, a follower may use its available
        # room plus its leader's safe motion. Propagate reductions around the
        # loop until every link holds, including links across start/finish.
        for _ in range(len(y)):
            limited = np.minimum(safe, np.min(room + safe[None, :], axis=1))
            if np.array_equal(limited, safe):
                break
            safe = limited
        self.speed = np.where(safe < advance, np.minimum(next_speed, safe / DT), next_speed)
        self.progress += safe
        self._time_laps(safe)
        self.vx = (next_x - self.x) / DT
        self.x = next_x
        if pit_active:
            limited = (phase == PitPhase.TO_BOX) | (phase == PitPhase.EXIT) | (phase == PitPhase.MERGE)
            self.speed[limited] = np.minimum(self.speed[limited], PIT_LIMIT)
        self._update_stints(safe, curve, effective_radius, grip)
        if pit_active:
            self._finish_pit_boundaries(pit_room - safe)
        self.decel = np.maximum(0.0, (initial_speed - self.speed) / DT)
        self.integrated_speed = self.speed.copy()
        self.steps += 1

    def _time_laps(self, advance):
        # Start each clock as its car reaches start/finish; count only full laps.
        distance = self.progress - self.timing_line
        entering = (distance >= 0) & np.isnan(self.timed_from) & (advance > 0)
        self.timed_from[entering] = self.time + DT * (1 - distance[entering] / advance[entering])
        completed = (distance // TRACK_LENGTH).astype(int)
        crossed = completed > self.laps
        if np.any(crossed):
            time = self.time + DT * (1 - (distance[crossed] % TRACK_LENGTH) / advance[crossed])
            elapsed = time - self.timed_from[crossed]
            self.last_lap[crossed] = elapsed - self.lap_times[crossed]
            self.lap_times[crossed] = elapsed
            self.laps[crossed] = completed[crossed]

    def snapshot(self) -> dict:
        """Return metrics and fleet data with each class ordered by race progress."""
        hy_order = np.argsort(-self.progress[:self.hypercars], kind="stable")
        gt_order = self.hypercars + np.argsort(-self.progress[self.hypercars:], kind="stable")
        gaps = -np.diff(self.progress[hy_order])
        y = self.progress % TRACK_LENGTH
        tire = tire_scalar(self.tire_temp, self.tire_wear)
        laps = int(np.sum(self.laps[:self.hypercars]))
        cars = []
        for order in (hy_order, gt_order):
            for rank, i in enumerate(order, start=1):
                entry = self.entries[i]
                cars.append({
                    "id": entry.id, "class": entry.category, "model": entry.model,
                    "number": entry.number, "color": entry.color, "accent": entry.accent,
                    "rank": rank, "x": float(self.x[i]), "target_x": float(self.target_x[i]), "y": float(y[i]),
                    "vx": float(self.vx[i]), "decel": float(self.decel[i]), "sigma_air": float(self.sigma_air[i]),
                    "v": float(self.speed[i]), "laps": int(self.laps[i]),
                    "last_lap": float(self.last_lap[i]) if self.laps[i] else None,
                    "gap": float(self.progress[order[0]] - self.progress[i]),
                    "tire": float(tire[i]), "track_limits_warnings": int(self.warnings[i]),
                    "tire_grip": float(tire[i]), "tire_temp": float(self.tire_temp[i]),
                    "tire_wear": float(self.tire_wear[i]), "fuel_frac": float(self.fuel_frac[i]),
                    "traffic_mem": float(self.traffic_mem[i]), "pit_armed": bool(self.pit_armed[i]),
                    "pit_phase": PitPhase(self.pit_phase[i]).name.lower(), "pit_box": float(self.pit_box[i]),
                    "pit_remaining": float(self.pit_remaining[i]), "pit_total": float(self.pit_total[i]),
                    "pit_fresh_tires": bool(self.pit_fresh_tires[i]), "pit_stops": int(self.pit_stops[i]),
                })
        return {
            "time": self.time, "generation": self.generation, "hypercars": self.hypercars,
            "stint_speed": self.stint_speed,
            "leader_id": self.entries[int(np.argmax(self.progress))].id if self.entries else None,
            "gt3": self.gt3, "gap_std": float(np.std(gaps)) if gaps.size else 0.0,
            "p1_p2_gap": float(gaps[0]) if gaps.size else 0.0,
            "avg_hy_lap": float(np.sum(self.lap_times[:self.hypercars]) / laps) if laps else None,
            "overshoots": self.overshoots, "cars": cars,
        }
