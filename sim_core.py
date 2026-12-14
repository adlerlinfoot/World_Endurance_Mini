"""Fixed-step, deterministic multi-class traffic model for Circuit de la Sarthe.

Positions are car reference points in metres. Internally, distance is unwrapped
for ordering and timing. All traffic rules use modular distance on the circuit.
"""

from dataclasses import dataclass
from math import inf, sqrt

import numpy as np

TRACK_LENGTH = 13_626.0
DT = 0.05
CAR_SCALE = 0.75
CAR_LENGTH = round(4.8 * CAR_SCALE, 2)
CAR_WIDTH = 2.0 * CAR_SCALE
MIN_HEADWAY = 7.0
LANE_WIDTH = 1.8
ON_TRACK_LIMIT = 3
LANE_LIMIT = 4
WAKE_LANE_RANGE = 2
DIRTY_AIR_GRIP = 0.92
OFF_LINE_SCALAR = 0.76
LOOKAHEAD = 175.0
BRAKING_EFFICIENCY = 0.92
WAKE_LENGTH = 45.0
GRID_ROW_SPACING = 14.0
GRID_STAGGER = 3.0
GRID_SPEED = 18.0
GRID_LANE_HOLD = 85.0  # metres past start/finish before changing lanes
LANE_CHANGE_TIME = 0.70
CROSS_TRACK_TIME = 1.45
TRACTION_PUSH_TIME = 0.50
LINE_TRANSITION_GRACE = 0.35
TRACTION_SCRUB = 0.82
PORSCHE_START = 12150


def lane_mask(source, target):
    """Bit mask of the lane cells touched by the swept car body."""
    reach = 0.5 + CAR_WIDTH / (2 * LANE_WIDTH)
    left = np.maximum(-LANE_LIMIT, np.ceil(np.minimum(source, target) - reach)).astype(int) + LANE_LIMIT
    right = np.minimum(LANE_LIMIT, np.floor(np.maximum(source, target) + reach)).astype(int) + LANE_LIMIT
    return (2 << right) - (1 << left)


@dataclass(frozen=True, slots=True)
class Segment:
    start: int
    end: int
    name: str
    radius: float = inf
    line: tuple[int, int, int] = (0, 0, 0)

    @property
    def kind(self) -> str:
        return "STRAIGHT" if self.radius == inf else "CORNER"


RIGHT = (-2, 2, -2)
LEFT = (2, -2, 2)
SEGMENTS = (
    Segment(0, 1050, "Main Pit Straight & Dunlop Approach"),
    Segment(1050, 1650, "Dunlop Chicane & Esses", 155, RIGHT),
    Segment(1650, 2250, "Tertre Rouge", 195, RIGHT),
    Segment(2250, 4150, "Mulsanne Straight Part 1"),
    Segment(4150, 4500, "Forza / First Mulsanne Chicane", 88, LEFT),
    Segment(4500, 6350, "Mulsanne Straight Part 2"),
    Segment(6350, 6700, "Michelin / Second Mulsanne Chicane", 88, RIGHT),
    Segment(6700, 8350, "Mulsanne Straight Part 3 (Kink)"),
    Segment(8350, 8700, "Mulsanne Corner Hairpin", 62, RIGHT),
    Segment(8700, 10350, "Indianapolis Approach"),
    Segment(10350, 10950, "Indianapolis & Arnage Complex", 75, RIGHT),
    Segment(10950, 12150, "Arnage to Porsche Curves Blast"),
    Segment(PORSCHE_START, 13200, "Porsche Curves", 215, RIGHT),
    Segment(13200, 13626, "Ford Chicanes onto Main Straight", 68, LEFT),
)
ENDS = np.array([segment.end for segment in SEGMENTS])
STARTS = np.array([segment.start for segment in SEGMENTS])
RADII = np.array([segment.radius for segment in SEGMENTS])
LINES = np.array([segment.line for segment in SEGMENTS])
IS_CORNER = np.isfinite(RADII)
CORNER_STARTS = STARTS[IS_CORNER]
CORNER_RADII = RADII[IS_CORNER]


@dataclass(frozen=True, slots=True)
class CarClass:
    top_speed: float
    acceleration: float
    braking: float
    lateral_grip: float
    corner_pace: float
    porsche_pace: float


CLASSES = {
    # Race targets leave margin below the traction threshold through the
    # modeled corner complexes. The fast Porsche sweepers carry more speed.
    "HY": CarClass(95.0, 10.5, 28.0, 27.5, 0.855, 0.958),
    "GT3": CarClass(80.5, 7.2, 19.5, 19.0, 0.94, 0.937),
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
    """Segment index and ideal lane, for scalar or array positions."""
    y = np.asarray(y) % TRACK_LENGTH
    index = np.searchsorted(ENDS, y, side="right")
    fraction = (y - STARTS[index]) / (ENDS[index] - STARTS[index])
    phase = np.searchsorted([0.33, 0.67], fraction, side="right")
    return index, LINES[index, phase]


def apex_scalar(lane, ideal, is_corner):
    """The geometric and surface penalty for the selected racing line."""
    return np.where(
        is_corner,
        np.where(np.abs(lane) > ON_TRACK_LIMIT, 0.50, np.where(lane == ideal, 1.0, OFF_LINE_SCALAR)),
        np.where(np.abs(lane) > ON_TRACK_LIMIT, 0.55, 1.0),
    )


def tire_scalar(completed_laps):
    return np.maximum(0.0, 1.0 - 0.0085 * np.asarray(completed_laps))


def mass_scalar(distance_driven):
    return 0.985 + 0.015 * np.clip(np.asarray(distance_driven) / (14 * TRACK_LENGTH), 0, 1)


def air_scalars(gap, same_lane):
    """Straight tow and corner grip for the closest eligible leader."""
    return (
        np.where((gap > 8.0) & (gap <= WAKE_LENGTH) & same_lane, 1.04, 1.0),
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

    def __init__(self, hypercars: int = 12, gt3: int = 16, seed: int = 42):
        self.seed = seed
        self.reset(hypercars, gt3)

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
        self.start = np.empty(0)
        self.grid_car = np.empty(0, dtype=bool)
        self.timing_line = np.empty(0)
        self.timed_from = np.empty(0)
        self.lane = np.empty(0, dtype=int)
        self.lateral = np.empty(0)
        self.lane_from = np.empty(0)
        self.lane_target = np.empty(0, dtype=int)
        self.lane_ticks = np.empty(0, dtype=int)
        self.lane_duration = np.empty(0, dtype=int)
        self.lane_transition_timer = np.empty(0, dtype=int)
        self.passing = np.empty(0, dtype=bool)
        self.speed = np.empty(0)
        self.integrated_speed = np.empty(0)
        self.speed_override = np.empty(0, dtype=bool)
        self.warnings = np.empty(0, dtype=int)
        self.laps = np.empty(0, dtype=int)
        self.lap_times = np.empty(0)
        self.last_lap = np.empty(0)
        self.parameters = np.empty((0, 4))
        self.pace = np.empty((0, len(SEGMENTS)))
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
        self._add_car(category, slot, progress, grid_lane=(-2, 2)[side])

    def _add_car(self, category, slot, progress, *, grid_lane=None):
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
        pace = np.where(STARTS == PORSCHE_START, spec.porsche_pace, spec.corner_pace)
        self.pace = np.vstack((self.pace, pace))
        if grid_lane is None:
            index, lane = sector_at(progress)
            speed = min(61.0, 0.92 * params[0], pace[index] * sqrt(params[3] * RADII[index]))
            speed = min(speed, braking_target(np.array([progress % TRACK_LENGTH]), np.array([speed]),
                                              params[3:4], params[2:3] * 0.985,
                                              pace[IS_CORNER])[0])
        else:
            lane, speed = grid_lane, GRID_SPEED
        self.progress = np.append(self.progress, progress)
        self.start = np.append(self.start, progress)
        self.grid_car = np.append(self.grid_car, grid_lane is not None)
        timing_line = 0.0 if grid_lane is not None else np.ceil(progress / TRACK_LENGTH) * TRACK_LENGTH
        self.timing_line = np.append(self.timing_line, timing_line)
        self.timed_from = np.append(self.timed_from, self.time if progress == timing_line else np.nan)
        self.lane = np.append(self.lane, lane)
        self.lateral = np.append(self.lateral, lane)
        self.lane_from = np.append(self.lane_from, lane)
        self.lane_target = np.append(self.lane_target, lane)
        self.lane_ticks = np.append(self.lane_ticks, 0)
        self.lane_duration = np.append(self.lane_duration, 0)
        self.lane_transition_timer = np.append(self.lane_transition_timer, 0)
        self.passing = np.append(self.passing, False)
        self.speed = np.append(self.speed, speed)
        self.integrated_speed = np.append(self.integrated_speed, speed)
        self.speed_override = np.append(self.speed_override, False)
        self.warnings = np.append(self.warnings, 0)
        self.laps = np.append(self.laps, 0)
        self.lap_times = np.append(self.lap_times, 0.0)
        self.last_lap = np.append(self.last_lap, 0.0)

    def set_gt3_count(self, count: int):
        """Inject or remove LMGT3 traffic without restarting the Hypercar run."""
        self._validate_gt3(count)
        if count < self.gt3:
            end = self.hypercars + count
            self.entries = self.entries[:end]
            for field in ("progress", "start", "grid_car", "timing_line", "timed_from",
                          "lane", "lateral", "lane_from", "lane_target", "lane_ticks",
                          "lane_duration", "lane_transition_timer", "passing", "speed",
                          "integrated_speed", "speed_override", "warnings", "laps",
                          "lap_times", "last_lap", "parameters", "pace"):
                setattr(self, field, getattr(self, field)[:end])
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
        anchor = np.max(self.progress[self.hypercars:], initial=-inf) if self.gt3 else leader + TRACK_LENGTH
        # A small packet ahead of the leader makes the first catch observable.
        # Spread the rest around the lap; try forward alternatives if occupied.
        for slot in range(self.gt3, count):
            offset = 116 + slot * 38 if slot < 5 else 530 + (slot - 5) * 507
            progress = leader + offset
            progress = anchor - (anchor - progress) % TRACK_LENGTH
            while True:
                _, lane = sector_at(progress)
                separation = (self.progress - progress) % TRACK_LENGTH
                occupied = self._lane_masks() & lane_mask(lane, lane)
                if not np.any((occupied != 0) & ((separation < 24) | (separation > TRACK_LENGTH - 24))):
                    break
                progress += 27.0
            self._add_car("GT3", slot, progress)

    def _wake(self, gaps):
        offsets = self.lane[None, :] - self.lane[:, None]
        nearby = np.where((np.abs(offsets) <= WAKE_LANE_RANGE) & (gaps > 0), gaps, inf)
        leader = np.argmin(nearby, axis=1)
        rows = np.arange(len(self.lane))
        return air_scalars(nearby[rows, leader], offsets[rows, leader] == 0)

    def _lane_masks(self):
        return lane_mask(self.lane_from, self.lane_target)

    def _clear(self, car, lane, gaps, masks, rear, front):
        row = gaps[car]
        new_lanes = lane_mask(self.lateral[car], lane) & ~masks[car]
        overlap = (masks & new_lanes) != 0
        return not np.any(overlap & ((row <= front) | (row >= TRACK_LENGTH - rear))
                          & np.isfinite(row))

    def _begin_lane_change(self, car, lane, masks, *, racing_line=False, passing=False, traction_loss=False):
        travel = max(1, abs(lane - self.lateral[car]))
        duration = LANE_CHANGE_TIME + (travel - 1) * (CROSS_TRACK_TIME - LANE_CHANGE_TIME) / 3
        ticks = round((TRACTION_PUSH_TIME if traction_loss else duration) / DT)
        self.lane_from[car] = self.lateral[car]
        self.lane_target[car] = lane
        self.lane_ticks[car] = self.lane_duration[car] = ticks
        self.lane_transition_timer[car] = ticks + round(LINE_TRANSITION_GRACE / DT) if racing_line else 0
        self.passing[car] = passing
        masks[car] = lane_mask(self.lateral[car], lane)

    def _advance_lane_changes(self):
        active = self.lane_ticks > 0
        self.lane_ticks[active] -= 1
        progress = 1 - self.lane_ticks[active] / self.lane_duration[active]
        fraction = progress**2 * (3 - 2 * progress)
        origin = self.lane_from[active]
        self.lateral[active] = origin + (self.lane_target[active] - origin) * fraction
        self.lane[active] = np.rint(self.lateral[active]).astype(int)
        finished = active & (self.lane_ticks == 0)
        self.lane_from[finished] = self.lane_target[finished]
        self.passing[finished] = False
        self.lane_transition_timer = np.maximum(0, self.lane_transition_timer - 1)

    def _change_lines(self, gaps, masks, released, ideal, planned, clean, corner_cap,
                      pace, top, braking, approach, pass_feasible):
        """Reserve the source, destination and any intermediate lane."""
        same_lane = np.where((masks[:, None] & masks[None, :]) != 0, gaps, inf)
        leaders = np.argmin(same_lane, axis=1)
        headway = same_lane[np.arange(len(self.lane)), leaders]
        preferred = np.minimum(np.minimum(top, corner_cap * pace), approach)
        blocked = pass_feasible & (headway <= 32.0) & (self.speed[leaders] + 0.35 < preferred)
        eligible = released & (self.lane_ticks == 0)
        for car in np.flatnonzero(eligible & (blocked | (self.lane != planned))):
            lane, desired = self.lane[car], planned[car]
            curve = np.isfinite(corner_cap[car])
            if abs(lane) > ON_TRACK_LIMIT:
                recovery = ON_TRACK_LIMIT if lane > 0 else -ON_TRACK_LIMIT
                if self._clear(car, recovery, gaps, masks, 10, 22):
                    self._begin_lane_change(car, recovery, masks)
                continue
            if blocked[car]:
                best_lane = lane
                best_speed = self.speed[leaders[car]]
                for candidate in (lane - 1, lane + 1):
                    if abs(candidate) > ON_TRACK_LIMIT or not self._clear(car, candidate, gaps, masks, 10, 22):
                        continue
                    line = 1.0 if candidate == ideal[car] else OFF_LINE_SCALAR
                    limit = corner_cap[car] * line
                    if self.speed[car] - braking[car] * DT > corner_cap[car] * OFF_LINE_SCALAR:
                        continue
                    cap = min(top[car], limit * pace[car], approach[car])
                    # Closing on a car just beyond the merge window still costs speed.
                    target_gaps = np.where((masks & lane_mask(candidate, candidate)) != 0, gaps[car], inf)
                    ahead = int(np.argmin(target_gaps))
                    if target_gaps[ahead] <= 32:
                        cap = min(cap, self.speed[ahead])
                    if cap > best_speed + 0.35:
                        best_speed, best_lane = cap, candidate
                if best_lane != lane:
                    self._begin_lane_change(car, best_lane, masks, passing=True)
                    continue
            line_change = desired != 0 and clean[car]
            can_change = line_change or self.speed[car] - braking[car] * DT <= corner_cap[car] * OFF_LINE_SCALAR
            if lane != desired and can_change:
                rear, front = (MIN_HEADWAY, MIN_HEADWAY) if curve else (10, 32)
                if self._clear(car, desired, gaps, masks, rear, front):
                    self._begin_lane_change(car, desired, masks, racing_line=line_change)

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
        speed = self.speed.copy()
        self.speed_override |= speed > self.integrated_speed + 1e-9
        gaps = (y[None, :] - y[:, None]) % TRACK_LENGTH
        np.fill_diagonal(gaps, inf)
        segment, ideal = sector_at(y)
        radius = RADII[segment]
        curve = IS_CORNER[segment]
        ahead_segment, ahead_lane = sector_at(y + speed * CROSS_TRACK_TIME)
        planned = np.where(IS_CORNER[ahead_segment], ahead_lane, ideal)
        released = ~self.grid_car | (self.progress >= GRID_LANE_HOLD)
        masks = self._lane_masks()
        top, acceleration, braking, lateral = self.parameters.T
        tire = tire_scalar(self.laps)
        mass = mass_scalar(self.progress - self.start)
        limp = np.where(tire <= 0.05, 0.35, 1.0)
        top = top * (0.97 + 0.03 * tire) * limp
        braking = braking * tire * mass
        tow, dirty_air = self._wake(gaps)
        clean = dirty_air == 1.0
        grip = lateral * tire * dirty_air
        ideal_cap = np.where(curve, np.sqrt(grip * np.where(curve, radius, 0)), inf)
        pace = self.pace[np.arange(len(y)), segment]
        approach = braking_target(y, speed, grip, braking, self.pace[:, IS_CORNER])
        pass_segment, _ = sector_at(y + speed * LANE_CHANGE_TIME)
        entering_on_pass = (pass_segment != segment) & IS_CORNER[pass_segment]
        entry_distance = (STARTS[pass_segment] - y) % TRACK_LENGTH
        pass_radius = np.where(entering_on_pass, RADII[pass_segment], 0.0) * OFF_LINE_SCALAR**2
        # Decline a pass if the car would enter the corner before completing
        # the move and could not brake for the tighter off-line radius.
        passing_grip = lateral * tire * DIRTY_AIR_GRIP
        safe_entry_speed_sq = passing_grip * pass_radius + 2 * BRAKING_EFFICIENCY * braking * entry_distance
        pass_feasible = ~entering_on_pass | (speed**2 <= safe_entry_speed_sq)
        self._change_lines(gaps, masks, released, ideal, planned, clean, ideal_cap,
                           pace, top, braking, approach, pass_feasible)
        line = apex_scalar(self.lane, ideal, curve)
        # The swept entry-to-apex path is the racing line during a deliberate
        # clean-air transition. Keep its radius for 0.35 s at the phase boundary.
        on_planned_line = clean & (self.lane_transition_timer > 0) & (np.abs(self.lane) <= ON_TRACK_LIMIT)
        line = np.where(curve & on_planned_line, 1.0, line)
        effective_radius = radius * line**2
        corner_cap = ideal_cap * line
        free_speed = np.where(curve, top, top * tow * line)
        target = np.minimum(np.minimum(free_speed, corner_cap * pace), approach)
        if np.any(self.passing):
            # A pass can straddle a corner entry. Its braking target follows
            # the tighter lane and the wake of the car being overtaken.
            passing = self.passing
            pass_approach = braking_target(y[passing], speed[passing], passing_grip[passing],
                                           braking[passing], pace=OFF_LINE_SCALAR)
            target[passing] = np.minimum(target[passing], pass_approach)
        preparing = released & ~on_planned_line & ((planned != self.lane) | (self.lane_ticks > 0))
        target = np.where(preparing, np.minimum(target, ideal_cap * pace * OFF_LINE_SCALAR), target)
        target = np.where(self.grid_car & (self.progress < 0), np.minimum(target, GRID_SPEED), target)

        rows = np.arange(len(y))
        lane_gaps = np.where((masks[:, None] & masks[None, :]) != 0, gaps, inf)
        leader = np.argmin(lane_gaps, axis=1)
        headway = lane_gaps[rows, leader]
        # Anticipate queues. The separate hard constraint also covers sudden
        # scrubs, stopped cars, and simultaneously braking chains.
        if np.any(np.isfinite(headway)):
            room = headway - MIN_HEADWAY - speed * 0.30
            follow = np.full(len(y), inf)
            near = headway <= 95
            follow[near] = np.where(
                room[near] >= 0,
                np.sqrt(speed[leader[near]]**2 + 2 * braking[near] * np.maximum(0, room[near])),
                np.maximum(0, speed[leader[near]] + room[near] / 0.65),
            )
            target = np.minimum(target, follow)
        power = acceleration * mass * limp * np.maximum(0, 1 - (speed / free_speed)**2)
        change = np.clip(target - speed, -braking * DT, power * DT)
        next_speed = speed + change

        over_limit = curve & (next_speed**2 / effective_radius > grip + 1e-10)
        lost_grip = over_limit & (self.passing | self.speed_override)
        for car in np.flatnonzero(lost_grip):
            outside = -1 if SEGMENTS[segment[car]].line[0] < 0 else 1
            pushed = max(-LANE_LIMIT, min(LANE_LIMIT, self.lane[car] + outside))
            if pushed != self.lane_target[car] and self._clear(car, pushed, gaps, masks, MIN_HEADWAY, MIN_HEADWAY):
                self._begin_lane_change(car, pushed, masks, traction_loss=True)
        speed[lost_grip] *= TRACTION_SCRUB
        next_speed[lost_grip] *= TRACTION_SCRUB
        self.speed_override &= next_speed > target + 1e-9
        self.warnings += lost_grip
        self.overshoots += int(np.count_nonzero(lost_grip))

        advance = 0.5 * (speed + next_speed) * DT
        lane_gaps = np.where((masks[:, None] & masks[None, :]) != 0, gaps, inf)
        room = np.maximum(0, lane_gaps - MIN_HEADWAY - 1e-9)
        safe = advance
        # For each directed same-lane link, a follower may use its available
        # room plus its leader's safe motion. Propagate reductions around the
        # loop until every link holds, including links across start/finish.
        for _ in range(len(y)):
            limited = np.minimum(safe, np.min(room + safe[None, :], axis=1))
            if np.array_equal(limited, safe):
                break
            safe = limited
        self.speed = np.where(safe < advance, np.minimum(next_speed, safe / DT), next_speed)
        self.integrated_speed = self.speed.copy()
        self.progress += safe
        self._time_laps(safe)
        self._advance_lane_changes()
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
        masks = self._lane_masks()
        tire = tire_scalar(self.laps)
        laps = int(np.sum(self.laps[:self.hypercars]))
        cars = []
        for order in (hy_order, gt_order):
            for rank, i in enumerate(order, start=1):
                entry = self.entries[i]
                cars.append({
                    "id": entry.id, "class": entry.category, "model": entry.model,
                    "number": entry.number, "color": entry.color, "accent": entry.accent,
                    "rank": rank, "x": int(self.lane[i]), "lateral_x": float(self.lateral[i]), "y": float(y[i]),
                    "reserved_lanes": int(masks[i]),
                    "v": float(self.speed[i]), "laps": int(self.laps[i]),
                    "last_lap": float(self.last_lap[i]) if self.laps[i] else None,
                    "gap": float(self.progress[order[0]] - self.progress[i]),
                    "tire": float(tire[i]), "track_limits_warnings": int(self.warnings[i]),
                })
        return {
            "time": self.time, "generation": self.generation, "hypercars": self.hypercars,
            "gt3": self.gt3, "gap_std": float(np.std(gaps)) if gaps.size else 0.0,
            "p1_p2_gap": float(gaps[0]) if gaps.size else 0.0,
            "avg_hy_lap": float(np.sum(self.lap_times[:self.hypercars]) / laps) if laps else None,
            "overshoots": self.overshoots, "cars": cars,
        }
