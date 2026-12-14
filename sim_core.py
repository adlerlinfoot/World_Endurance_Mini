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
LOOKAHEAD = 260.0
WAKE_LENGTH = 45.0
GRID_ROW_SPACING = 14.0
GRID_STAGGER = 3.0
GRID_SPEED = 18.0
GRID_LANE_HOLD = 85.0  # metres past start/finish before changing lanes
LANE_CHANGE_TIME = 0.70
CROSS_TRACK_TIME = 1.45
TRACTION_PUSH_TIME = 0.50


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
    Segment(1050, 1650, "Dunlop Chicane & Esses", 115, RIGHT),
    Segment(1650, 2250, "Tertre Rouge", 140, RIGHT),
    Segment(2250, 4150, "Mulsanne Straight Part 1"),
    Segment(4150, 4500, "Forza / First Mulsanne Chicane", 65, LEFT),
    Segment(4500, 6350, "Mulsanne Straight Part 2"),
    Segment(6350, 6700, "Michelin / Second Mulsanne Chicane", 65, RIGHT),
    Segment(6700, 8350, "Mulsanne Straight Part 3 (Kink)"),
    Segment(8350, 8700, "Mulsanne Corner Hairpin", 48, RIGHT),
    Segment(8700, 10350, "Indianapolis Approach"),
    Segment(10350, 10950, "Indianapolis & Arnage Complex", 55, RIGHT),
    Segment(10950, 12150, "Arnage to Porsche Curves Blast"),
    Segment(12150, 13200, "Porsche Curves", 135, RIGHT),
    Segment(13200, 13626, "Ford Chicanes onto Main Straight", 45, LEFT),
)
ENDS = np.array([segment.end for segment in SEGMENTS])
STARTS = np.array([segment.start for segment in SEGMENTS])
RADII = np.array([segment.radius for segment in SEGMENTS])
LINES = np.array([segment.line for segment in SEGMENTS])
CORNER_STARTS = STARTS[np.isfinite(RADII)]
CORNER_RADII = RADII[np.isfinite(RADII)]


@dataclass(frozen=True, slots=True)
class CarClass:
    top_speed: float
    acceleration: float
    braking: float
    lateral_grip: float


CLASSES = {
    "HY": CarClass(95.0, 4.2, 12.0, 23.5),
    "GT3": CarClass(80.5, 3.0, 8.25, 16.5),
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
        np.where(np.abs(lane) > ON_TRACK_LIMIT, 0.50, np.where(lane == ideal, 1.0, 0.76)),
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
        np.where(gap <= 25.0, 0.92, 1.0),
    )


def braking_target(y, speed, grip, braking):
    """Use the nominal lookahead or the car's stopping distance, if farther."""
    distance = (CORNER_STARTS - y[:, None]) % TRACK_LENGTH
    # Reserve one integration step so the speed target is met at the boundary.
    step_distance = speed * DT
    stopping_distance = np.divide(speed**2, 2 * braking, out=np.zeros_like(speed, dtype=float), where=braking > 0)
    horizon = np.maximum(LOOKAHEAD, stopping_distance + step_distance)
    remaining = np.maximum(0.0, distance - step_distance[:, None])
    limit = np.sqrt(grip[:, None] * CORNER_RADII + 2 * braking[:, None] * remaining)
    return np.min(np.where(distance <= horizon[:, None], limit, inf), axis=1)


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
        if type(hypercars) is not int or not 2 <= hypercars <= 24:
            raise ValueError("Hypercar count must be an integer from 2 to 24.")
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
        self.speed = np.empty(0)
        self.warnings = np.empty(0, dtype=int)
        self.laps = np.empty(0, dtype=int)
        self.lap_times = np.empty(0)
        self.last_lap = np.empty(0)
        self.parameters = np.empty((0, 4))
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
        if grid_lane is None:
            index, lane = sector_at(progress)
            speed = min(61.0, 0.92 * params[0], 0.97 * sqrt(params[3] * RADII[index]))
            speed = min(speed, braking_target(np.array([progress % TRACK_LENGTH]), np.array([speed]),
                                              params[3:4], params[2:3] * 0.985)[0])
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
        self.speed = np.append(self.speed, speed)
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
                          "lane_duration", "speed", "warnings", "laps", "lap_times",
                          "last_lap", "parameters"):
                setattr(self, field, getattr(self, field)[:end])
        elif not self.steps:
            first_gt3_row = (self.hypercars + 1) // 2
            for slot in range(self.gt3, count):
                self._add_grid_car("GT3", slot, first_row=first_gt3_row)
        else:
            self._inject_gt3(count)
        self.gt3 = count

    def _inject_gt3(self, count):
        leader = np.max(self.progress[:self.hypercars])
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

    def _begin_lane_change(self, car, lane, masks, *, traction_loss=False):
        travel = max(1, abs(lane - self.lateral[car]))
        duration = LANE_CHANGE_TIME + (travel - 1) * (CROSS_TRACK_TIME - LANE_CHANGE_TIME) / 3
        ticks = round((TRACTION_PUSH_TIME if traction_loss else duration) / DT)
        self.lane_from[car] = self.lateral[car]
        self.lane_target[car] = lane
        self.lane_ticks[car] = self.lane_duration[car] = ticks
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

    def _change_lines(self, gaps, masks, released, ideal, planned, corner_cap, top, braking, approach):
        """Reserve the source, destination and any intermediate lane."""
        same_lane = np.where((masks[:, None] & masks[None, :]) != 0, gaps, inf)
        leaders = np.argmin(same_lane, axis=1)
        headway = same_lane[np.arange(len(self.lane)), leaders]
        preferred = np.minimum(np.minimum(top, corner_cap), approach)
        blocked = (headway <= 32.0) & (self.speed[leaders] + 0.35 < preferred)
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
                    line = 1.0 if candidate == ideal[car] else 0.76
                    limit = corner_cap[car] * line
                    if self.speed[car] - braking[car] * DT > corner_cap[car] * 0.76:
                        continue
                    cap = min(top[car], limit, approach[car])
                    # Closing on a car just beyond the merge window still costs speed.
                    target_gaps = np.where((masks & lane_mask(candidate, candidate)) != 0, gaps[car], inf)
                    ahead = int(np.argmin(target_gaps))
                    if target_gaps[ahead] <= 32:
                        cap = min(cap, self.speed[ahead])
                    if cap > best_speed + 0.35:
                        best_speed, best_lane = cap, candidate
                if best_lane != lane:
                    self._begin_lane_change(car, best_lane, masks)
                    continue
            if lane != desired and self.speed[car] - braking[car] * DT <= corner_cap[car] * 0.76:
                rear, front = (MIN_HEADWAY, MIN_HEADWAY) if curve else (10, 32)
                if self._clear(car, desired, gaps, masks, rear, front):
                    self._begin_lane_change(car, desired, masks)

    def step(self, count: int = 1):
        """Advance by count fixed physics ticks and return the simulation."""
        for _ in range(count):
            self._tick()
        return self

    def _tick(self):
        y = self.progress % TRACK_LENGTH
        speed = self.speed.copy()
        gaps = (y[None, :] - y[:, None]) % TRACK_LENGTH
        np.fill_diagonal(gaps, inf)
        segment, ideal = sector_at(y)
        radius = RADII[segment]
        curve = np.isfinite(radius)
        ahead_segment, ahead_lane = sector_at(y + speed * CROSS_TRACK_TIME)
        planned = np.where(np.isfinite(RADII[ahead_segment]), ahead_lane, ideal)
        released = ~self.grid_car | (self.progress >= GRID_LANE_HOLD)
        masks = self._lane_masks()
        top, acceleration, braking, lateral = self.parameters.T
        tire = tire_scalar(self.laps)
        mass = mass_scalar(self.progress - self.start)
        limp = np.where(tire <= 0.05, 0.35, 1.0)
        top = top * (0.97 + 0.03 * tire) * limp
        braking = braking * tire * mass
        tow, dirty_air = self._wake(gaps)
        grip = lateral * tire * dirty_air
        ideal_cap = np.where(curve, np.sqrt(grip * np.where(curve, radius, 0)), inf)
        approach = braking_target(y, speed, grip, braking)
        self._change_lines(gaps, masks, released, ideal, planned, ideal_cap, top, braking, approach)
        line = apex_scalar(self.lane, ideal, curve)
        effective_radius = radius * line**2
        corner_cap = ideal_cap * line
        free_speed = np.where(curve, top, top * tow * line)
        target = np.minimum(np.minimum(free_speed, corner_cap), approach)
        preparing = released & ((planned != self.lane) | (self.lane_ticks > 0))
        target = np.where(preparing, np.minimum(target, ideal_cap * 0.76), target)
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

        lost_grip = curve & (next_speed**2 / effective_radius > grip + 1e-10)
        for car in np.flatnonzero(lost_grip):
            outside = -1 if SEGMENTS[segment[car]].line[0] < 0 else 1
            pushed = max(-LANE_LIMIT, min(LANE_LIMIT, self.lane[car] + outside))
            if pushed != self.lane_target[car] and self._clear(car, pushed, gaps, masks, MIN_HEADWAY, MIN_HEADWAY):
                self._begin_lane_change(car, pushed, masks, traction_loss=True)
        speed[lost_grip] *= 0.8
        next_speed[lost_grip] *= 0.8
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
            "gt3": self.gt3, "gap_std": float(np.std(gaps)), "p1_p2_gap": float(gaps[0]),
            "avg_hy_lap": float(np.sum(self.lap_times[:self.hypercars]) / laps) if laps else None,
            "overshoots": self.overshoots, "cars": cars,
        }
