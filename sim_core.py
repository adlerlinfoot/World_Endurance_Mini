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
PORSCHE_START = 12150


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

    @property
    def kind(self) -> str:
        return "STRAIGHT" if self.radius == inf else "CORNER"


RIGHT = 1
LEFT = -1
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
DIRECTIONS = np.array([segment.direction for segment in SEGMENTS])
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
    """Segment index and continuous ideal lateral position."""
    y = np.asarray(y) % TRACK_LENGTH
    index = np.searchsorted(ENDS, y, side="right")
    fraction = (y - STARTS[index]) / (ENDS[index] - STARTS[index])
    return index, -DIRECTIONS[index] * np.cos(2 * np.pi * fraction)


def apex_scalar(x, ideal, is_corner):
    """Effective-radius factor from position on the continuous racing line."""
    on_track = np.abs(x) <= ON_TRACK_LIMIT
    corner_line = np.maximum(0.74, 1.0 - 0.13 * np.abs(x - ideal))
    return np.where(on_track, np.where(is_corner, corner_line, 1.0), 0.52)


def tire_scalar(completed_laps):
    return np.maximum(0.0, 1.0 - 0.0085 * np.asarray(completed_laps))


def mass_scalar(distance_driven):
    return 0.985 + 0.015 * np.clip(np.asarray(distance_driven) / (14 * TRACK_LENGTH), 0, 1)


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
        self.x = np.empty(0)
        self.target_x = np.empty(0)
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
        pace = np.where(STARTS == PORSCHE_START, spec.porsche_pace, spec.corner_pace)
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
        self.start = np.append(self.start, progress)
        self.grid_car = np.append(self.grid_car, grid_x is not None)
        timing_line = 0.0 if grid_x is not None else np.ceil(progress / TRACK_LENGTH) * TRACK_LENGTH
        self.timing_line = np.append(self.timing_line, timing_line)
        self.timed_from = np.append(self.timed_from, self.time if progress == timing_line else np.nan)
        self.x = np.append(self.x, x)
        self.target_x = np.append(self.target_x, x)
        self.pass_leader = np.append(self.pass_leader, -1)
        self.pushing = np.append(self.pushing, False)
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
                          "x", "target_x", "pass_leader", "pushing", "speed",
                          "integrated_speed", "speed_override", "warnings", "laps",
                          "lap_times", "last_lap", "parameters", "pace"):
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
        next_entry = -DIRECTIONS[next_segment]
        entry_distance = (STARTS[next_segment] - y) % TRACK_LENGTH
        entry_time = np.abs(self.x - next_entry) / MAX_LAT_RATE + DT
        lining_up = IS_CORNER[next_segment] & (entry_distance <= self.speed * entry_time)

        _, next_ideal = sector_at(y + self.speed * DT)
        racing_target = np.where(lining_up, next_entry, next_ideal)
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
            options = np.flatnonzero(clear & (usable_speed > self.speed[leader[car]] + 0.35))
            if options.size:
                best = min(options, key=lambda i: (-usable_speed[i], lateral_travel[i]))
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
        released = ~self.grid_car | (self.progress >= GRID_LANE_HOLD)
        top, acceleration, braking, lateral = self.parameters.T
        tire = tire_scalar(self.laps)
        mass = mass_scalar(self.progress - self.start)
        limp = np.where(tire <= 0.05, 0.35, 1.0)
        top = top * (0.97 + 0.03 * tire) * limp
        braking = braking * tire * mass
        tow, dirty_air = self._wake(gaps)
        grip = lateral * tire * dirty_air
        pace = self.pace[np.arange(len(y)), segment]
        approach = braking_target(y, speed, grip, braking, self.pace[:, IS_CORNER])
        line = apex_scalar(self.x, ideal, curve)
        effective_radius = radius * line**2
        corner_cap = np.where(curve, np.sqrt(grip * np.where(curve, effective_radius, 0)), inf)
        free_speed = np.where(curve, top, top * tow * line)
        target = np.minimum(np.minimum(free_speed, corner_cap * pace), approach)
        late_pass = self._plan_steering(y, segment, gaps, target, released)
        next_x, swept = self._steering_step(gaps)
        target = np.where(self.grid_car & (self.progress < 0), np.minimum(target, GRID_SPEED), target)

        rows = np.arange(len(y))
        body_gaps = np.where(swept, gaps, inf)
        leader = np.argmin(body_gaps, axis=1)
        headway = body_gaps[rows, leader]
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

        advance = 0.5 * (speed + next_speed) * DT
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
        self.integrated_speed = self.speed.copy()
        self.progress += safe
        self._time_laps(safe)
        self.x = next_x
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
        tire = tire_scalar(self.laps)
        laps = int(np.sum(self.laps[:self.hypercars]))
        cars = []
        for order in (hy_order, gt_order):
            for rank, i in enumerate(order, start=1):
                entry = self.entries[i]
                cars.append({
                    "id": entry.id, "class": entry.category, "model": entry.model,
                    "number": entry.number, "color": entry.color, "accent": entry.accent,
                    "rank": rank, "x": float(self.x[i]), "target_x": float(self.target_x[i]), "y": float(y[i]),
                    "v": float(self.speed[i]), "laps": int(self.laps[i]),
                    "last_lap": float(self.last_lap[i]) if self.laps[i] else None,
                    "gap": float(self.progress[order[0]] - self.progress[i]),
                    "tire": float(tire[i]), "track_limits_warnings": int(self.warnings[i]),
                })
        return {
            "time": self.time, "generation": self.generation, "hypercars": self.hypercars,
            "leader_id": self.entries[int(np.argmax(self.progress))].id if self.entries else None,
            "gt3": self.gt3, "gap_std": float(np.std(gaps)) if gaps.size else 0.0,
            "p1_p2_gap": float(gaps[0]) if gaps.size else 0.0,
            "avg_hy_lap": float(np.sum(self.lap_times[:self.hypercars]) / laps) if laps else None,
            "overshoots": self.overshoots, "cars": cars,
        }
