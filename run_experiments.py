
"""Run repeatable, fixed-step Monte Carlo races without starting the dashboard."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import partial
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from sim_core import DT, PIT_ENTRY, PIT_EXIT, SEGMENTS, TRACK_LENGTH, PitPhase, Simulation, sector_at

HYPERCARS = 12
DEFAULT_GT3 = 16
TOP_CONSTRUCTORS = {"Toyota", "BMW", "Ferrari"}
PRE_FCY_SECONDS = 20.0
MECHANICAL_EVENTS = {"puncture", "hybrid_reset", "brake_fade", "terminal_dnf"}
CONTACT_EVENTS = {"rub", "spin", "pileup", "fireball"}
POLICY_PAIRS = tuple((hy, gt) for hy in ("greedy", "selective") for gt in ("hold_line", "yield"))


@dataclass(frozen=True)
class RaceConfig:
    seed: int
    laps: int
    gt3: int
    top_ballast_kg: int | None
    hazard_mult: float
    hypercar_policy: str = "selective"
    gt3_policy: str = "hold_line"
    rolling_encounter: bool = False


@dataclass(frozen=True)
class Transit:
    car: int
    lap: int
    start: float
    end: float
    pitted: bool
    service: float


def constructor(model):
    return "Aston Martin" if model.startswith("Aston Martin ") else model.split()[0]


def crossings(progress, advance, station):
    distance = (progress - station) % TRACK_LENGTH
    cars = np.flatnonzero((advance > 0) & (distance < advance))
    return cars, DT * (1 - distance[cars] / advance[cars])


class RaceLog:
    def __init__(self, size, target_laps):
        self.target_laps = target_laps
        self.laps = np.zeros(size, dtype=int)
        self.delay = np.zeros(size)
        self.wear = np.zeros(size)
        self.fcy_time = np.zeros(size)
        self.finished_at = np.full(size, np.inf)
        self.finished_laps = np.zeros(size, dtype=int)
        self.flag_time = math.inf
        self.flag_gap = None
        self.gap_spreads = []
        self.rows = []
        self.events = []
        self.windows = []
        self.gates = {}
        self.transits = []

    def sample(self, sim, advance, delay, wear):
        now = sim.time
        end = now + DT
        active = ~np.isfinite(self.finished_at) & ~sim.retired
        since_start = np.clip((end - sim.timed_from) / DT, 0, 1)
        since_start = np.nan_to_num(since_start)
        self.delay += delay * since_start * active
        self.wear += wear * since_start * active
        under_fcy = now < sim.fcy_until
        if under_fcy:
            self.fcy_time += DT * since_start * active

        changed = np.flatnonzero((sim.laps > self.laps) & active)
        times = sim.timed_from[changed] + sim.lap_times[changed]
        if not math.isfinite(self.flag_time):
            contenders = times[(changed < sim.hypercars) & (sim.laps[changed] >= self.target_laps)]
            if contenders.size:
                self.flag_time = float(np.min(contenders))
                at_flag = sim.progress[:sim.hypercars] - advance[:sim.hypercars] * (end - self.flag_time) / DT
                order = np.sort(at_flag[~sim.retired[:sim.hypercars]])[::-1]
                self.flag_gap = float(order[0] - order[3]) if order.size >= 4 else None
        if end <= self.flag_time and (sim.steps + 1) % round(1 / DT) == 0:
            lead_lap = sim.lead_lap_progress()
            if lead_lap.size >= 3:
                self.gap_spreads.append(float(np.std(np.diff(lead_lap))))
        for i, finish in zip(changed, times):
            entry = sim.entries[i]
            # Carry the fraction after the timing line into the following lap.
            carry = max(0.0, min(1.0, (end - finish) / DT))
            row = {
                "car_id": entry.id, "class": entry.category, "constructor": constructor(entry.model),
                "grid_position": int(i + 1 if i < sim.hypercars else i + 1 - sim.hypercars),
                "lap": int(sim.laps[i]), "lap_end_s": float(finish), "lap_time_s": float(sim.last_lap[i]),
                "gt3_delay_s": float(max(0, self.delay[i] - carry * delay[i])),
                "wear_added_pct": float(100 * max(0, self.wear[i] - carry * wear[i])),
                "tire_wear_end_pct": float(100 * sim.tire_wear[i]),
                "fcy_s": float(max(0, self.fcy_time[i] - carry * DT * under_fcy)),
                "pit_stops_to_date": int(sim.pit_stops[i]),
                "pit_cycles": 0, "pre_fcy_pit_cycles": 0, "green_pit_cycles": 0,
                "pre_fcy_pit_gain_s": None,
            }
            self.rows.append(row)
            self.delay[i] = carry * delay[i]
            self.wear[i] = carry * wear[i]
            self.fcy_time[i] = carry * DT * under_fcy
            if finish >= self.flag_time - 1e-8:
                self.finished_at[i] = finish
                self.finished_laps[i] = sim.laps[i]
        self.laps[:] = sim.laps

        progress = sim.progress[:sim.hypercars]
        motion = advance[:sim.hypercars]
        cars, offsets = crossings(progress, motion, PIT_ENTRY)
        for car, offset in zip(cars, offsets):
            if active[car]:
                self.gates[car] = (now + offset, int(self.laps[car]) + 1, int(sim.pit_stops[car]))
        cars, offsets = crossings(progress, motion, PIT_EXIT)
        for car, offset in zip(cars, offsets):
            entered = self.gates.pop(car, None)
            if entered is None or not active[car]:
                continue
            start, lap, prior_stops = entered
            pitted = sim.pit_stops[car] > prior_stops
            # Exclude incomplete service and abnormal pit traversals from road controls.
            if pitted or sim.pit_phase[car] == PitPhase.RACE:
                self.transits.append(Transit(int(car), lap, float(start), float(now + offset),
                                             bool(pitted), float(sim.pit_total[car]) if pitted else 0.0))

    def pit_effects(self, sim):
        """Return service-adjusted losses and pre-FCY gains against green cycles."""
        windows = self.windows

        def overlaps(gate):
            return [start for start, end in windows if start < gate.end and end > gate.start]

        classified = [(gate, overlaps(gate)) for gate in self.transits
                      if gate.end <= self.finished_at[gate.car] and gate.start < self.flag_time]
        road = [(gate, flags) for gate, flags in classified if not gate.pitted]
        green_road = [gate for gate, flags in road if not flags]
        row_lookup = {(row["car_id"], row["lap"]): row for row in self.rows}
        green_costs, pre_costs = [], []
        for gate, flags in classified:
            if not gate.pitted:
                continue
            row = row_lookup.get((sim.entries[gate.car].id, gate.lap))
            if row is not None:
                row["pit_cycles"] += 1
            onset = next((t for t in flags if 0 < t - gate.start <= PRE_FCY_SECONDS), None)
            if onset is None and flags:
                continue
            if row is not None:
                row["pre_fcy_pit_cycles" if onset is not None else "green_pit_cycles"] += 1
            if onset is None:
                controls = green_road
            else:
                controls = [control for control, shared in road if onset in shared]
            closest = sorted((item for item in controls if abs(item.start - gate.start) <= 90.0),
                             key=lambda item: abs(item.start - gate.start))[:4]
            if not closest:
                continue
            reference = median(item.end - item.start for item in closest)
            loss = (gate.end - gate.start) - gate.service - reference
            if onset is None:
                green_costs.append(loss)
            else:
                pre_costs.append((gate, row, loss))

        # Same-race baseline controls for its field, pace and circuit. A race
        # with no matched green cycle cannot support an estimated gain.
        green_baseline = median(green_costs) if green_costs else None
        gains = []
        if green_baseline is not None:
            for gate, row, loss in pre_costs:
                gain = green_baseline - loss
                gains.append((gate.car, gain))
                if row is not None:
                    row["pre_fcy_pit_gain_s"] = (row["pre_fcy_pit_gain_s"] or 0.0) + gain
        return green_costs, pre_costs, gains


class ObservedRace(Simulation):
    def __init__(self, config, log):
        self.log = log
        super().__init__(HYPERCARS, config.gt3, seed=config.seed, problems_enabled=True,
                         crashes_enabled=True, hazard_mult=config.hazard_mult, tick_observer=log.sample,
                         hypercar_policy=config.hypercar_policy, gt3_policy=config.gt3_policy)
        if config.rolling_encounter:
            # Give every policy the same catch. Time full laps from each
            # car's rolling start, so the preview counts no partial laps.
            chicane = next(s for s in SEGMENTS if s.name == "Forza / First Mulsanne Chicane")
            anchor = chicane.start - 110
            self.progress[:HYPERCARS] = anchor - 22 * np.arange(HYPERCARS)
            self.progress[HYPERCARS:] = anchor + 63 + 18 * np.arange(config.gt3 - 1, -1, -1)
            _, self.x[:] = sector_at(self.progress)
            self.target_x[:] = self.x
            self.speed[:] = self.integrated_speed[:] = np.where(self.is_gt3, 41, 54)
            self.timing_line[:] = self.progress
            self.timed_from[:] = 0
            self.grid_car[:] = False
        if config.top_ballast_kg is not None:
            for i, entry in enumerate(self.entries[:HYPERCARS]):
                if constructor(entry.model) in TOP_CONSTRUCTORS:
                    self.ballast_kg[i] = config.top_ballast_kg

    def _radio(self, kind, message, car=None, *, location=None):
        super()._radio(kind, message, car, location=location)
        self.log.events.append((self.time, kind))

    def _deploy_fcy(self, seconds, car, reason):
        started = super()._deploy_fcy(seconds, car, reason)
        if started:
            self.log.windows.append([self.time, self.fcy_until])
        return started

    def _suspend_race(self, cars, origin):
        if self.time < self.fcy_until and self.log.windows:
            self.log.windows[-1][1] = self.time
        super()._suspend_race(cars, origin)


def run_race(config):
    log = RaceLog(HYPERCARS + config.gt3, config.laps)
    race = ObservedRace(config, log)
    deadline = 600 * (config.laps + 1)
    while race.time < min(deadline, log.flag_time + 900):
        if np.all(race.retired | np.isfinite(log.finished_at)) or (
            not math.isfinite(log.flag_time) and np.all(race.retired[:HYPERCARS])
        ):
            break
        race.step(1)
    finishers = np.flatnonzero(np.isfinite(log.finished_at[:HYPERCARS]))
    order = sorted(finishers, key=lambda i: (-log.finished_laps[i], log.finished_at[i]))
    waiting = ~race.retired[:HYPERCARS] & ~np.isfinite(log.finished_at[:HYPERCARS])
    status = "finished" if np.isfinite(log.flag_time) else "time_limit" if np.any(waiting) else "no_finisher"
    flag = log.flag_time if math.isfinite(log.flag_time) else race.time
    race_hours = flag / 3600
    green, pre, gains = log.pit_effects(race)
    podium_upsets = {i for i in order[:3] if i >= HYPERCARS // 2}
    fcy_upsets = podium_upsets & {car for car, gain in gains if gain > 0}
    hy_rows = [row for row in log.rows if row["class"] == "HY"]
    lap_times = [row["lap_time_s"] for row in hy_rows]
    gt3_times = [row["lap_time_s"] for row in log.rows if row["class"] == "GT3"]
    completed_laps = len(log.rows)
    counts = Counter(kind for time, kind in log.events if time <= flag)
    collisions = sum(counts[event] for event in CONTACT_EVENTS)
    mechanical = sum(counts[event] for event in MECHANICAL_EVENTS)
    incidents_through_finish = sum(kind in CONTACT_EVENTS or kind in MECHANICAL_EVENTS for _, kind in log.events)
    fcy_count = sum(start <= flag for start, _ in log.windows)
    fcy_seconds = sum(max(0, min(end, flag) - start) for start, end in log.windows)
    p4_same_lap = len(order) >= 4 and log.finished_laps[order[0]] == log.finished_laps[order[3]]
    summary = {
        **asdict(config), "status": status, "flag_time_s": flag, "tracked_time_s": race.time,
        "hy_laps_completed": len(lap_times), "hy_classified": len(order),
        "hy_dnf": int(np.count_nonzero(race.retired[:HYPERCARS] & ~np.isfinite(log.finished_at[:HYPERCARS]))),
        "hy_unclassified": int(np.count_nonzero(waiting)),
        "hy_lap_mean_s": float(np.mean(lap_times)) if lap_times else None,
        "gt3_lap_mean_s": mean(gt3_times) if gt3_times else None,
        "lead_lap_gap_sigma_m": mean(log.gap_spreads) if log.gap_spreads else None,
        "completed_car_laps": completed_laps,
        "incidents_through_finish": incidents_through_finish,
        "incidents_per_100_laps": 100 * incidents_through_finish / completed_laps if completed_laps else None,
        "hy_lap_sd_s": float(np.std(lap_times, ddof=1)) if len(lap_times) > 1 else None,
        "gt3_delay_per_hy_lap_s": float(np.mean([row["gt3_delay_s"] for row in hy_rows])) if hy_rows else None,
        "hy_wear_pct_per_lap": float(np.mean([row["wear_added_pct"] for row in hy_rows])) if hy_rows else None,
        "incidents": collisions + mechanical, "collisions": collisions, "mechanical_faults": mechanical,
        "incidents_per_race_hour": (collisions + mechanical) / race_hours if race_hours else None,
        "fcy_count": fcy_count, "fcy_seconds": fcy_seconds,
        "fcy_per_race_hour": fcy_count / race_hours if race_hours else None,
        "p1_p4_gap_at_flag_m": log.flag_gap,
        "p1_p4_finish_gap_s": float(log.finished_at[order[3]] - log.finished_at[order[0]]) if p4_same_lap else None,
        "winner": constructor(race.entries[order[0]].model) if order else None,
        "podium_upset": int(bool(podium_upsets)) if order else None,
        "fcy_associated_upset": int(bool(fcy_upsets)) if order else None,
        "matched_green_pit_cycles": len(green), "matched_pre_fcy_pit_cycles": len(pre),
        "pre_fcy_gain_observations": len(gains), "pre_fcy_gain_mean_s": float(np.mean([gain for _, gain in gains])) if gains else None,
        "green_pit_loss_mean_s": float(np.mean(green)) if green else None,
        "pre_fcy_pit_loss_mean_s": float(np.mean([loss for _, _, loss in pre])) if pre else None,
    }
    ranks = {car: rank for rank, car in enumerate(order, 1)}
    for row in log.rows:
        if row["class"] == "HY":
            row["finish_rank"] = ranks.get(row["grid_position"] - 1)
        else:
            row["finish_rank"] = None
    return summary, log.rows


def sweep_cases(seeds, laps, sweep="all", rolling_encounter=False):
    plans = defaultdict(list)
    for seed in seeds:
        if sweep != "baseline":
            for level, (hy, gt) in enumerate(POLICY_PAIRS, 1):
                plans[RaceConfig(seed, laps, DEFAULT_GT3, None, 1.0, hy, gt, rolling_encounter)].append(("D", level))
        if sweep == "policies":
            continue
        for level in (0, 8, 16, 24):
            plans[RaceConfig(seed, laps, level, None, 1.0)].append(("A", level))
        for level in (0, 15, 30, 45):
            plans[RaceConfig(seed, laps, DEFAULT_GT3, level, 1.0)].append(("B", level))
        for level in (0.5, 1.0, 2.0):
            plans[RaceConfig(seed, laps, DEFAULT_GT3, None, level)].append(("C", level))
    return plans


def policy_comparison(summary):
    comparisons = []
    for hy, gt in POLICY_PAIRS:
        runs = [row for row in summary if row["sweep"] == "D" and
                (row["hypercar_policy"], row["gt3_policy"]) == (hy, gt)]
        if not runs:
            continue
        completed_laps = sum(row["completed_car_laps"] for row in runs)
        comparison = {"hypercar_policy": hy, "gt3_policy": gt, "runs": len(runs),
                      "finished_runs": sum(row["status"] == "finished" for row in runs)}
        for metric in ("hy_lap_mean_s", "lead_lap_gap_sigma_m", "gt3_lap_mean_s"):
            values = [row[metric] for row in runs if row[metric] is not None]
            comparison[metric] = mean(values) if values else None
        comparison["incidents_per_100_laps"] = (
            100 * sum(row["incidents_through_finish"] for row in runs) / completed_laps if completed_laps else None)
        comparisons.append(comparison)
    return comparisons


def checkpoint_run(config, cache, version):
    identity = json.dumps(asdict(config), sort_keys=True)
    key = hashlib.sha256((version + identity).encode()).hexdigest()[:20]
    path = cache / f"{key}.json"
    if not path.exists():
        payload = run_race(config)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    return config, path


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def interval(values):
    """Mean and interquartile range over seed-level observations."""
    values = [v for v in values if v is not None]
    if not values:
        return math.nan, math.nan, math.nan
    low, high = np.percentile(values, [25, 75])
    return float(np.mean(values)), float(low), float(high)


def render_figures(folder, summary, laps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e4ebf2", "axes.axisbelow": True, "figure.dpi": 120,
        "axes.labelcolor": "#283945", "text.color": "#182938",
    })
    blue, orange, green = "#21669b", "#bc5918", "#087e72"

    def groups(sweep):
        runs = [row for row in summary if row["sweep"] == sweep and row["status"] == "finished"]
        return {level: [row for row in runs if row["level"] == level]
                for level in sorted({row["level"] for row in summary if row["sweep"] == sweep})}

    def series(ax, data, metric, color):
        levels = list(data)
        bounds = np.asarray([interval([row[metric] for row in data[level]]) for level in levels])
        ax.plot(levels, bounds[:, 0], "o-", color=color, lw=1.8)
        ax.fill_between(levels, bounds[:, 1], bounds[:, 2], color=color, alpha=.19, linewidth=0, label="Seed IQR")
        ax.set_xticks(levels)
        if np.isfinite(bounds).any():
            ax.legend(frameon=False)
        else:
            ax.text(.5, .5, "No comparable finishes", ha="center", va="center", transform=ax.transAxes)

    def save(fig, name, title, note):
        fig.suptitle(title, fontsize=15, weight="bold")
        fig.text(.5, .015, note, ha="center", va="bottom", fontsize=8, color="#475b6d")
        fig.tight_layout(rect=(0, .07, 1, .91))
        fig.savefig(folder / name, dpi=300, facecolor="white")
        plt.close(fig)

    a = groups("A")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.1))
    finished_a = {row["run_id"] for rows in a.values() for row in rows}
    lap_distribution = defaultdict(list)
    for row in laps:
        if row["run_id"] in finished_a and row["class"] == "HY":
            lap_distribution[row["level"]].append(row["lap_time_s"])
    bounds = np.asarray([interval(lap_distribution[level]) for level in a])
    left.plot(list(a), bounds[:, 0], "o-", color=blue, lw=1.8)
    left.fill_between(list(a), bounds[:, 1], bounds[:, 2], color=blue, alpha=.19, linewidth=0, label="Lap IQR")
    left.set(title="Hypercar lap time", xlabel="LMGT3 entries", ylabel="Lap time (s)", xticks=list(a))
    if np.isfinite(bounds).any():
        left.legend(frameon=False)
    series(right, a, "gt3_delay_per_hy_lap_s", orange)
    right.set(title="Time lost behind LMGT3 traffic", xlabel="LMGT3 entries", ylabel="Delay per Hypercar lap (s)")
    save(fig, "fig1_traffic_accordion.png", "Multi-class traffic and lap-time volatility",
         "Left shading shows the middle 50% of laps. Right shading shows the middle 50% of seed means.")

    b = groups("B")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.3))
    series(left, b, "p1_p4_finish_gap_s", blue)
    left.set(title="P1–P4 finish gap", xlabel="Ballast on leading constructors (kg)", ylabel="Gap on the same lap (s)")
    names = sorted({row["winner"] for races in b.values() for row in races if row["winner"]})
    levels = list(b)
    base = np.zeros(len(levels))
    colors = plt.get_cmap("tab20").colors
    for i, name in enumerate(names):
        share = np.array([100 * sum(row["winner"] == name for row in b[level])
                          / max(1, sum(row["winner"] is not None for row in b[level])) for level in levels])
        right.bar(levels, share, width=9, bottom=base, color=colors[(2 * i) % len(colors)], label=name)
        base += share
    right.set(title="Constructor win share", xlabel="Ballast on leading constructors (kg)", ylabel="Share of wins (%)",
              xticks=levels, ylim=(0, 100))
    if names:
        right.legend(frameon=False, ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.22))
    save(fig, "fig2_bop_convergence.png", "Ballast and Hypercar race convergence",
         "Toyota, BMW and Ferrari receive the swept mass. Win share uses classified races.")

    c = groups("C")
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    series(ax, c, "pre_fcy_gain_mean_s", green)
    ax.axhline(0, color="#637788", lw=1, linestyle="--")
    levels = list(c)
    ax.set(title="Service-adjusted pit gain versus a green cycle", ylabel="Net time gained (s)",
           xlabel="Mechanical hazard multiplier")
    ax.set_xticks(levels, [f"{level:g}×\n(n={sum(row['pre_fcy_gain_mean_s'] is not None for row in c[level])})"
                           for level in levels])
    if not any(row["pre_fcy_gain_mean_s"] is not None for rows in c.values() for row in rows):
        ax.texts[0].set_text("No matched pre-FCY pit cycles in this sample")
    save(fig, "fig3_fcy_pit_advantage.png", "Pit timing around Full Course Yellow",
         "Entry within 20 s before FCY onset. Green cycles are the same-race reference (0 s). n counts matched seeds.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--laps", type=int, default=40, help="winner's race distance (default 40 laps)")
    parser.add_argument("--seeds", type=int, default=30, help="number of consecutive seeds (default 30)")
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 1) - 1)))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--sweep", choices=("all", "baseline", "policies"), default="all")
    parser.add_argument("--rolling-encounter", action="store_true", help="start policy runs in traffic at the first chicane")
    args = parser.parse_args()
    if min(args.laps, args.seeds, args.jobs) < 1 or args.seed_start < 0:
        parser.error("laps, seeds and jobs must be positive, and seed-start must be nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / ".runs"
    cache.mkdir(exist_ok=True)
    version = hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("sim_core.py").read_bytes()).hexdigest()
    plans = sweep_cases(range(args.seed_start, args.seed_start + args.seeds), args.laps, args.sweep, args.rolling_encounter)
    paths = {}
    work = partial(checkpoint_run, cache=cache, version=version)
    if args.jobs == 1:
        for count, config in enumerate(plans, 1):
            config, path = work(config)
            paths[config] = path
            print(f"{count}/{len(plans)} complete", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            tasks = [pool.submit(work, config) for config in plans]
            for count, task in enumerate(as_completed(tasks), 1):
                config, path = task.result()
                paths[config] = path
                print(f"{count}/{len(plans)} complete | seed {config.seed} | {plans[config]}", flush=True)
    labelled = sorted((sweep, level, config.seed, config) for config, labels in plans.items() for sweep, level in labels)
    summary, laps = [], []
    for sweep, level, seed, config in labelled:
        run, lap_rows = json.loads(paths[config].read_text(encoding="utf-8"))
        tag = {"sweep": sweep, "level": level, "run_id": f"{sweep}-{level:g}-{seed}"}
        summary.append({**tag, **run})
        laps.extend({**tag, "seed": seed, "hypercar_policy": config.hypercar_policy,
                     "gt3_policy": config.gt3_policy, **row} for row in lap_rows)
    hazard_groups = defaultdict(list)
    for row in summary:
        if row["sweep"] == "C" and row["status"] == "finished":
            hazard_groups[row["level"]].append(row)
    for row in summary:
        group = hazard_groups[row["level"]] if row["sweep"] == "C" else []
        row["regime_podium_upset_probability"] = sum(r["podium_upset"] for r in group) / len(group) if group else None
        row["regime_fcy_associated_upset_probability"] = (
            sum(r["fcy_associated_upset"] for r in group) / len(group) if group else None
        )
    write_csv(args.output / "monte_carlo_summary.csv", summary)
    if laps:
        write_csv(args.output / "lap_telemetry.csv", laps)
    comparison = policy_comparison(summary)
    if comparison:
        if args.rolling_encounter:
            metrics = ("hy_lap_mean_s", "lead_lap_gap_sigma_m", "incidents_per_100_laps", "gt3_lap_mean_s")
            signatures = {tuple(round(row[key], 2) if row[key] is not None else None for key in metrics)
                          for row in comparison}
            if len(signatures) != len(POLICY_PAIRS):
                raise RuntimeError("The rolling-encounter preview did not distinguish all four policy pairs.")
        write_csv(args.output / "traffic_policy_comparison.csv", comparison)
        path = args.output / "traffic_policy_comparison.json"
        path.write_text(json.dumps(comparison, allow_nan=False), encoding="utf-8")
    if args.sweep != "policies":
        render_figures(args.output, summary, laps)


if __name__ == "__main__":
    main()
