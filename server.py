"""Serve the single-file dashboard and a shared simulation over WebSocket."""

import asyncio
import json
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from sim_core import (
    AMBIENT_TEMP, CAR_LENGTH, CAR_WIDTH, CRASH_LENGTH, CRASH_WIDTH, DT,
    LANE_LIMIT, LANE_WIDTH, MAX_BALLAST_KG, MAX_GT3, MAX_HYPERCARS, MIN_HEADWAY,
    ON_TRACK_LIMIT, PIT_BOX_X, PIT_ENTRY, PIT_EXIT, PIT_LIMIT, PIT_MERGE_X, PIT_SPEED_LINE, PIT_X,
    REPAIR_SECONDS, SEGMENTS, SPIN_SECONDS, TIRE_SERVICE_SECONDS, TRACK_LENGTH, TRACK_WIDTH, WAKE_LATERAL_RANGE,
    WAKE_LENGTH, Problem, Simulation,
)

FRAME_INTERVAL = 1 / 30
INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Configure(Command):
    type: Literal["configure"]
    hypercars: Annotated[int, Field(ge=2, le=MAX_HYPERCARS)] | None = None
    gt3: Annotated[int, Field(ge=0, le=MAX_GT3)] | None = None
    speed: Literal[1, 2, 5, 10, 100] | None = None
    stint_speed: Literal[1, 4] | None = None
    crashes_enabled: bool | None = None
    problems_enabled: bool | None = None
    hypercar_policy: Literal["greedy", "selective"] | None = None
    gt3_policy: Literal["hold_line", "yield"] | None = None


class Pause(Command):
    type: Literal["pause"]
    paused: bool


Seed = Annotated[int, Field(ge=0, le=4294967295)]


class ResetOptions(Command):
    seed: Seed | None = None


class Reset(ResetOptions):
    type: Literal["reset"]


class DemoProblem(Command):
    type: Literal["demo_problem"]
    car_id: Annotated[str, Field(pattern=r"^(HY|GT3)-[1-9][0-9]?$")]
    problem: Literal["PUNCTURE", "HYBRID_RESET", "BRAKE_FADE", "TERMINAL_DNF"]
    generation: Annotated[int, Field(ge=0)]


class Ballast(Command):
    type: Literal["ballast"]
    car_id: Annotated[str, Field(pattern=r"^(HY|GT3)-[1-9][0-9]?$")]
    action: Literal["add", "reset"]
    generation: Annotated[int, Field(ge=0)]


COMMAND = TypeAdapter(Annotated[Configure | Pause | Reset | DemoProblem | Ballast, Field(discriminator="type")])
TRACK = {
    "type": "track",
    "length": TRACK_LENGTH,
    "car_length": CAR_LENGTH,
    "car_width": CAR_WIDTH,
    "track_width": TRACK_WIDTH,
    "headway": MIN_HEADWAY,
    "collision_length": CRASH_LENGTH,
    "collision_width": CRASH_WIDTH,
    "lane_min": -LANE_LIMIT,
    "lane_max": LANE_LIMIT,
    "on_track_limit": ON_TRACK_LIMIT,
    "max_ballast_kg": MAX_BALLAST_KG,
    "lane_width": LANE_WIDTH,
    "wake": WAKE_LENGTH,
    "wake_lateral_range": WAKE_LATERAL_RANGE,
    "ambient_temp": AMBIENT_TEMP,
    "spin_seconds": SPIN_SECONDS,
    "pit": {
        "entry": PIT_ENTRY, "speed_line": PIT_SPEED_LINE, "exit": PIT_EXIT,
        "x": PIT_X, "box_x": PIT_BOX_X, "merge_x": PIT_MERGE_X,
        "limit": PIT_LIMIT, "tire_service": TIRE_SERVICE_SECONDS, "repair_service": REPAIR_SECONDS,
    },
    "segments": [
        {"name": s.name, "start": s.start, "end": s.end, "kind": s.kind,
         "radius": s.radius if s.kind == "CORNER" else None, "direction": s.direction}
        for s in SEGMENTS
    ],
}


class Race:
    def __init__(self):
        self.sim = Simulation()
        self.paused = True
        self.speed = 1
        self.remainder = 0.0
        self.updated = asyncio.Event()
        self.publish()

    def publish(self):
        self.frame = json.dumps({
            "type": "state", "paused": self.paused, "speed": self.speed, **self.sim.snapshot(),
        }, separators=(",", ":"), allow_nan=False)
        self.updated.set()
        self.updated = asyncio.Event()

    def command(self, message: Configure | Pause | Reset | DemoProblem | Ballast):
        if isinstance(message, Configure):
            if message.hypercars is not None and message.hypercars != self.sim.hypercars:
                self.sim.reset(message.hypercars, message.gt3)
                self.remainder = 0
                self.paused = True
            elif message.gt3 is not None:
                self.sim.set_gt3_count(message.gt3)
            if message.speed is not None:
                self.speed = message.speed
            if message.stint_speed is not None:
                self.sim.set_stint_speed(message.stint_speed)
            if message.crashes_enabled is not None:
                self.sim.crashes_enabled = message.crashes_enabled
            if message.problems_enabled is not None:
                self.sim.problems_enabled = message.problems_enabled
            self.sim.set_traffic_policies(message.hypercar_policy, message.gt3_policy)
        elif isinstance(message, Pause):
            self.paused = message.paused
        elif isinstance(message, DemoProblem):
            return self.demo_problem(message)
        elif isinstance(message, Ballast):
            return self.change_ballast(message)
        else:
            self.sim.reset(seed=message.seed)
            self.remainder = 0
            self.paused = True

    def demo_problem(self, message: DemoProblem) -> dict:
        response = {"type": "demo_result", "ok": False}
        if message.generation != self.sim.generation:
            return {**response, "message": "The race has reset. Select a car from the new grid."}
        try:
            entry = self.sim.trigger_problem(message.car_id, Problem[message.problem])
        except ValueError as error:
            return {**response, "message": str(error)}
        self.publish()
        return {**response, "ok": True, "message": f"Demo applied to #{entry.number} {entry.model}. See the incident feed."}

    def change_ballast(self, message: Ballast) -> dict:
        response = {"type": "ballast_result", "car_id": message.car_id, "ok": False}
        if message.generation != self.sim.generation:
            return {**response, "message": "The race has reset. Select a car from the new grid."}
        try:
            self.sim.adjust_ballast(message.car_id, reset=message.action == "reset")
        except ValueError as error:
            return {**response, "message": str(error)}
        self.publish()
        return {**response, "ok": True}

    async def run(self):
        loop = asyncio.get_running_loop()
        previous = loop.time()
        deadline = previous + FRAME_INTERVAL
        while True:
            await asyncio.sleep(max(0, deadline - loop.time()))
            now = loop.time()
            if not self.paused:
                self.remainder = min(self.remainder + min(now - previous, 0.25) * self.speed, 4.0)
                generation = self.sim.generation
                budget = 128
                while not self.paused and self.sim.generation == generation and budget:
                    ticks = min(16, budget, int(self.remainder / DT))
                    if not ticks:
                        break
                    self.sim.step(ticks)
                    self.remainder -= ticks * DT
                    budget -= ticks
                    if self.speed == 100:
                        await asyncio.sleep(0)
            self.publish()
            previous = now
            deadline += max(1, int((now - deadline) / FRAME_INTERVAL) + 1) * FRAME_INTERVAL


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.race = Race()
    runner = asyncio.create_task(app.state.race.run())
    try:
        yield
    finally:
        runner.cancel()
        with suppress(asyncio.CancelledError):
            await runner


app = FastAPI(title="World Endurance Mini", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=INDEX.parent), name="static")
experiment_process = None
experiment_folder = None


@app.get("/api/experiments")
async def experiment_status():
    if experiment_process is None:
        return {"status": "idle"}
    result = experiment_process.poll()
    response = {"status": "running" if result is None else "complete" if result == 0 else "failed",
                "output": str(experiment_folder.relative_to(INDEX.parent.parent))}
    if result == 0:
        response["comparison"] = json.loads((experiment_folder / "traffic_policy_comparison.json").read_text("utf-8"))
        response["csv_url"] = "/api/experiments/comparison.csv"
    return response


@app.get("/api/experiments/comparison.csv")
async def download_policy_comparison():
    if experiment_process is None or experiment_process.poll() != 0:
        raise HTTPException(status_code=404, detail="No completed traffic-policy comparison.")
    return FileResponse(experiment_folder / "traffic_policy_comparison.csv", media_type="text/csv",
                        filename="traffic_policy_comparison.csv")


@app.post("/api/experiments")
async def start_experiment(preset: Literal["preview", "full"] = "preview"):
    global experiment_process, experiment_folder
    if experiment_process is not None and experiment_process.poll() is None:
        return await experiment_status()
    root = INDEX.parent.parent
    experiment_folder = root / "results" / ("dashboard-preview" if preset == "preview" else "dashboard-full")
    experiment_folder.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-u", str(root / "run_experiments.py"), "--output", str(experiment_folder),
            "--jobs", "2", "--sweep", "policies"]
    if preset == "preview":
        args += ["--laps", "1", "--seeds", "1", "--rolling-encounter"]
    else:
        args += ["--seeds", "20"]
    with (experiment_folder / "run.log").open("a", encoding="utf-8") as log:
        experiment_process = subprocess.Popen(args, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return await experiment_status()


@app.get("/", include_in_schema=False)
async def dashboard():
    return FileResponse(INDEX, media_type="text/html")


@app.post("/api/reset")
async def reset_race(options: ResetOptions | None = None,
                     seed: Annotated[int | None, Query(ge=0, le=4294967295)] = None):
    race: Race = app.state.race
    race.command(Reset(type="reset", seed=seed if seed is not None else options.seed if options else None))
    race.publish()
    return json.loads(race.frame)


@app.websocket("/ws")
async def websocket_endpoint(socket: WebSocket):
    await socket.accept()
    race: Race = socket.app.state.race

    async def stream():
        await socket.send_json(TRACK)
        while True:
            frame, next_frame = race.frame, race.updated
            await socket.send_text(frame)
            await next_frame.wait()

    async def controls():
        while True:
            event = await socket.receive()
            if event["type"] == "websocket.disconnect":
                return
            raw = event.get("text")
            if raw is None or len(raw) > 1024:
                continue
            try:
                command = COMMAND.validate_json(raw)
            except ValidationError:
                # Malformed commands drop independently of the state stream.
                continue
            result = race.command(command)
            if result is not None:
                await socket.send_json(result)

    tasks = [asyncio.create_task(stream()), asyncio.create_task(controls())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except (WebSocketDisconnect, OSError):
        pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
