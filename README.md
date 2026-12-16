# World Endurance Mini

An agent-based model of Hypercar and LMGT3 traffic at Le Mans. Watch a line of Hypercars compress behind slower traffic, then stretch as the cars find gaps to pass and accelerate out of corners.

## Run the dashboard

From the repository root, with Python 3.11 or newer and a virtual environment active:

```sh
python -m pip install -r requirements.txt
uvicorn server:app --reload
```

Open http://127.0.0.1:8000. The dashboard uses Canvas and the same-origin `/ws` connection. All tabs share one running simulation.

The race opens at 33.3 m/s in double-file rows spaced 14 m apart. Cars line up at lateral offsets −0.45 and +0.45. Pole is on the start/finish line, with a 120 m gap from the final Hypercar row to the first LMGT3 row. The grid supports up to 32 Hypercars and 62 LMGT3 cars. Press **Start** to release the grid. The **Simulation controls** section expands to show the grid, speed, stint and incident settings. The timing tower shows Hypercar and LMGT3 together and animates changes in class position. Select a row for tire and fuel telemetry. Cars can accelerate when the race goes green and hold their lateral positions through the first 85 m past the line. Changing LMGT3 count on the grid changes its rear rows. In a full rolling start, the Hypercars need time to catch the back of the LMGT3 field. To see the effect sooner, start with **LMGT3 traffic** at `0`, then raise it to `20` during the run to place traffic ahead. Changing Hypercar count or pressing **Reset** stages a fresh grid at the selected simulation speed. Choose **600 m detail** to see both sides of the start/finish line. Click the strip to recenter that view or use the arrow keys to pan. Hover over a car to see its speed and exact longitudinal and lateral position.

The zoomed view beside the map follows the overall race leader and shows its speed, lap and nearby traffic. The gap chart shows the last 90 simulation seconds. Gap spread is the population standard deviation of adjacent longitudinal gaps among timed, running lead-lap Hypercars. With fewer than three eligible cars, the dashboard shows a dash. P1–P2 is the longitudinal distance between the first two Hypercars. Both values are in metres and use unwrapped race progress. Average lap time covers complete Hypercar laps from one start/finish crossing to the next.

## Pit lane and Soft stints

The cyan pit road runs from 13,280 m through start/finish to 420 m, with the 60 km/h limit enforced from 13,550 m. Cars stop in their assigned box and refuel before any tire change. The limiter ends at pit exit, allowing cars to accelerate during the merge. The first 33 stalls are spaced 10 m apart. Larger grids use additional box positions within the same 40–360 m window. Stalled cars wait for a gap before rejoining pit traffic. [FIA WEC sporting regulations](https://www.fia.com/system/files/documents/2026_fia_world_endurance_championship_sporting_regulations_clean_v1.2wmsc.pdf#page=39)

All cars start on 88°C Softs in dry 24°C conditions. Corner load heats the tires, straights cool them, and sustained high lateral load adds wear. Stops above 42% wear add 10.5 seconds for fresh 45°C Softs. Fuel use is calibrated to 13.5 laps for Hypercar and 15.5 laps for LMGT3. The AI uses a 45-second traffic memory to decide whether to undercut or extend a stint. The leaderboard shows temperature, grip, fuel and completed pit stops.

Use **4× Accelerated** to multiply fuel use and wear while keeping the physics clock, pit countdown and thermal rates at their normal scale. Combine it with **10×** simulation speed for a shorter wall-clock test.

## Run headlessly

```python
from sim_core import Simulation

for gt3 in (0, 20):
    race = Simulation(hypercars=12, gt3=0, seed=42)
    race.step(400)  # Start both experiments with the same grid for 20 seconds.
    race.set_gt3_count(gt3)
    race.step(5600)  # Measure at 300 simulation seconds.
    snapshot = race.snapshot()
    print(gt3, snapshot["gap_std"], snapshot["p1_p2_gap"], snapshot["avg_hy_lap"])
```

Physics advances in fixed 0.05 s ticks independently of the 30 Hz WebSocket stream. Hypercars use 10.5 m/s² base acceleration, 28.0 m/s² base braking and 27.5 m/s² base lateral grip. LMGT3s use 7.2 m/s², 19.5 m/s² and 19.0 m/s², respectively. The nominal lookahead is 175 m. Braking uses the distance needed to reach the upcoming corner target at 92% of effective braking capacity.

The strip shows five lateral guides from −2 to +2. The asphalt extends from −1.15 to +1.15 and the rest is runoff. Cars steer continuously at up to 2.2 lateral units per simulated second. The racing line uses cosine interpolation between each bend's turn-in, apex and exit points. The car's deviation from that line changes its effective radius, and both dashboard views draw the lateral position from the physics snapshot.

Each car has a 4.65 × 2.1 m footprint. Cars whose centers are less than 0.72 lateral units apart normally keep at least 12.4 m of longitudinal headway, including during steering and across start/finish. With crashes enabled, swept contact is checked against an 11.8 m by 0.84 lateral-unit hitbox. Both map views draw fixed-size sprites against 12 m of asphalt. On a straight or gentle curve, a car in the wake can begin a pass at a gap of 8–42 m if its potential speed exceeds the leader’s by more than 0.4 m/s. Passing uses offsets −0.85 and +0.85, checked from 9 m behind to 14 m ahead. On passing terrain the following controller brakes for a blocked lane within 18 m when there is no safe passing lane. Hard collision clearance still applies throughout the move. A passing car gets a 1.2% drag reduction within the 4–35 m wake window. Hover over or select a car to see its footprint, collision box and headway on the overview and diagnostic strip. A late pass or externally forced speed that exceeds available grip triggers an immediate 18% speed scrub and a rate-limited outward move, subject to clearance.

Pass an explicit seed to `Simulation(seed=42)` or `race.reset(seed=42)` for reproducible runs. With no seed, the browser and headless resets draw a new one. The active seed is available in the telemetry header, in `snapshot()["seed"]`, and on `race.active_seed`. `POST /api/reset?seed=42` and `POST /api/reset` with a JSON body of `{"seed": 42}` both replay a seed on the shared dashboard.

Run the headless regression suite with `python -m unittest -v`.

The dashboard offers a 100× target speed, limited by local CPU throughput.

## Monte Carlo report

```sh
python -m pip install -r requirements.txt
python run_experiments.py
```

Use **Hypercar policy** and **LMGT3 policy** under **Simulation controls** to switch protocols during a race. The defaults are Selective and Hold line.

**Run full sweep** compares the four traffic policy pairs over the same 20 seeds each, with a 40-lap winner's distance and 16 LMGT3s. **Run preview** uses one seed and one lap per pair, starting with a shared rolling catch at the first Mulsanne chicane. It checks that the four rows differ at the dashboard's displayed precision. Both run independently of the live race and display a comparison with a downloadable `traffic_policy_comparison.csv`. The table averages each race's class lap means and its one-second lead-lap gap σ samples. The incident rate pools collisions and mechanical faults through the end of tracking per 100 completed car-laps across both classes.

The CLI defaults to 30 seeds starting at 1000 and a 40-lap winner's distance, with 12 Hypercars, normal stint timing, crashes and mechanical problems enabled. It includes the original density, ballast, and hazard sweeps plus the four traffic-policy pairs. Pass `--sweep policies` or `--sweep baseline` to run a subset. Identical configurations share one simulation per seed. Completed races are checkpointed under `results/.runs/`. Repeat the same command to resume. Set `--jobs` to control CPU usage.

For a separate pipeline check, use `python run_experiments.py --laps 1 --seeds 1 --output results/smoke`. The three PNGs use 300 dpi. `monte_carlo_summary.csv` has one row per seed and regime, and `lap_telemetry.csv` contains one row per completed timed lap. Blank fields indicate unavailable comparisons. The smoke sample is for validation of the pipeline.

- **Passing delay** is the distance lost while following a GT3, expressed as equivalent seconds at the same car's pre-following speed. The comparison holds the current car state and its lookahead target fixed. It excludes flag neutralization and estimates direct traffic delay.
- **Finish gap** uses the first and fourth Hypercars' timing-line crossings if both finish on the same lap. The run summary also records the instantaneous gap in metres at the leader's checkered flag. **Tire degradation** sums fractional wear added during a lap in percentage points, including laps with a tire change. Incident and FCY rates use the time up to the leader's checkered flag.
- **Pre-FCY pit gain** applies to stops entering within 20 seconds before a Full Course Yellow starts, with the car still in the pit cycle when it starts. Pit transit time from entry to exit is adjusted for service duration and compared with nearby Hypercars traversing the same sector under the same flag period. The median matched green-cycle loss in that race is the zero reference. A positive gain means that the pre-FCY cycle lost less time than the green reference.
- **Podium upset** means a Hypercar starting P7–P12 finished in the top three. An **FCY-associated upset** also requires a measured positive pre-FCY pit gain for that car. The probabilities count races with at least one qualifying upset. They measure an association between timing and finishing position.

## Manufacturer pace and race incidents

Manufacturer archetypes vary top speed, grip, exit response, wear and mechanical hazard. Porsche 963 and the LMGT3 models without a listed archetype keep the class baseline with seeded driver variation. A car can lift to leave 16 m before a blocked corner approach. Corners that feed a long straight use an earlier brake marker and a slightly lower entry target. PUSH uses more fuel and tires to attack or cover pit laps. SAVE stretches a stint or manages time behind an LMGT3 train.

The dashboard starts with **Crashes** and **Mechanical Problems** off. Enable either independently in Race controls. Switching a feature off prevents new events of that type while current damage, service and flag periods continue. The default mechanical rate is 0.15 per car per simulated hour before manufacturer scaling. The incident feed records race-control and team radio messages, while the leaderboard shows pace modes and retirements. Under a Full Course Yellow, cars brake toward 80 km/h using their normal braking capability and hold position. Incidents during an active FCY leave its end time alone. There is a 45-second green-flag cooldown before another FCY can start. A spin on its own can call an FCY after the car has remained stranded inside ±0.75 lateral units for two seconds after the spin settles. A collision starts an eight-second cooldown for that pair. Side contact produces a small rate-limited nudge and speed scrub. For the first 25 seconds, contact outcomes that would cause a spin have a 50% chance of being downgraded to a rub, and minor rubs nudge each car by up to 0.15 lane units. During the opening lap of grids with 54 or more cars, drivers use the wider collision envelope for steering and apply cooperative headway before checking for impacts. Spins move affected cars immediately to the runoff. On-track wrecks and slow obstacles trigger a caution zone 450 m upstream and 50 m downstream. Drivers target 108 km/h and take the clear side. A pileup blocking both sides can suspend the race while marshals clear the road. After a spin, the car rolls forward in the runoff until it sees room ahead and enough time before approaching traffic arrives. If an obstruction ahead blocks the rejoin, it can reverse at low speed for up to 20 m in the runoff after checking rear clearance. If two recovering cars share the runoff, the following car lets the front one merge first. A rejoining car steers onto the near edge, holds that line for 25 m while it accelerates, and gets four seconds of lateral contact protection once it starts to merge.

To demonstrate a specific fault, choose it under **Demo problem**, click **Target car**, then click a car in a circuit view or on the leaderboard. The control applies one fault per use, even while paused or with random mechanical problems off.

The leaderboard shows each car's ballast. Select a car and use **+10 kg** to add weight up to 45 kg, or **Reset to 0 kg** to remove it. The race reset restores manufacturer starting ballast. Added mass reduces acceleration, braking and lateral grip, and increases distance-based tire wear.

## Pace calibration

The AI targets 83.3% of the reference grip-limited corner speed for Hypercar and 93.3% for LMGT3. In the Porsche Curves those targets are 95.8% and 93.7%, yielding about 265 km/h and 215 km/h. Temperature and wear affect the actual traction and braking available on each lap. Seeded drivers vary in their following distance, passing threshold, preferred side and pace. Seed 42 at 1× stint speed gives the following start/finish times.

| Headless grid | First lap | Second lap | Traction overshoots |
| --- | ---: | ---: | ---: |
| `Simulation(1, 0, seed=42)` | 3:28.017 | 3:27.028 | 0 |
| `Simulation(0, 1, seed=42)` | 3:57.613 | 3:56.640 | 0 |
| `Simulation(12, 0, seed=42)` | 3:26.996–3:32.785 | 3:26.241–3:28.050 | 0 |

The solo runs isolate clean air. In a full Hypercar grid, launch traffic spreads out the first laps. [FIA WEC 2025 Le Mans race classification](https://www.fiawec.com/en/race/summary/4933)

The 2D map follows the geographic centerline from [OpenStreetMap relation 2126739](https://www.openstreetmap.org/relation/2126739), version 32, with the 285° display rotation. The spline uses a single arc-length scale over the 13,626 m lap. Braking sectors and racing-line apexes follow the mapped bends, with separate Indianapolis and Arnage entries. The map interpolates between distinct 50 ms simulation ticks so duplicate WebSocket snapshots do not interrupt the motion. Map data © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright). Both views use the same map-scale conversion for lateral offsets, with small-screen limits for readability. The 1D diagnostic retains the simulation's lateral coordinates and collision dimensions. The pit road and stalls are on the inside of the circuit, at positive lateral offsets. The 2D pit road branches into the infield before the Ford bends. It shows three bands through the service area, with one fast lane and two bands for pit work and stopping. The entry and exit taper to the fast lane. The painted pit exit ends at the inside edge. Cars hold the inside lane for 60 m beyond pit exit before resuming normal steering. The circuit overview uses red Hypercar dots and amber LMGT3 dots and marks retired cars with a red X. The zoomed leader camera shows livery sprites with brake lights, and the unrolled diagnostic strip shows exact car footprints.

The grid and timing tower use livery colours from multiple WEC seasons. [Iron Lynx Le Mans livery](https://www.ironlynx.com/news/iron-lynx-highlights-day-and-night-for-special-le-mans-24-hours/) · [2025 Le Mans spotter guide](https://storage.googleapis.com/ecm-prod/assets/1/course/4933/2025-24h-le-mans-spotter-guide_a53c19.pdf) · [2025 Imola spotter guide](https://storage.googleapis.com/ecm-prod/assets/1/course/4930/2025-fia-wec-6-hours-of-imola-spotter-guide-v2_3857e5.pdf) · [2026 WEC spotter guide](https://www.fiawec.com/en/race/document/download/2328)


## Race audio

Click **Sound ON** in the dashboard to unlock Web Audio. It follows P1 overall by default. The onboard selector can lock to another active car. The display shows the listening car, gear, RPM, and the number of nearby exterior voices. The four closest cars are audible within 220 m, with a gradual fade from 110 m to 220 m and a Doppler shift as they pass. In the cockpit, several passages from that model’s onboard recordings crossfade into a roughly ten-second loop. RPM shapes its pitch, and throttle changes its level and filtering during acceleration and braking. A missing recording leaves that engine silent. Run the harvester to populate the local audio library.

Install the optional harvesting dependencies with `python -m pip install -r requirements-audio.txt`. Install FFmpeg and put it on PATH or supply its location with `--ffmpeg`. For YouTube, install a JavaScript runtime supported by yt-dlp, such as Node or Deno. The harvester enables Node when found on PATH.

```powershell
python harvest_wec_audio.py
python harvest_wec_audio.py --profile toyota_v6 --search-only --no-browser-cookies
python harvest_wec_audio.py --source "toyota_v6=C:/recordings/gr010-onboard.wav"
```

A run looks for onboard sources, rejects unsuitable titles and durations in automatic search, and writes WAV clips and a manifest under `static/audio/`. The 911 GT3 R, Ferrari 296 GT3, and Mustang GT3 have preferred onboard sources. Ambient selection favors steady passages with stronger low- and mid-frequency engine sound. The Chrome authentication retry is only used after an authentication error. Use `--no-browser-cookies` to keep the run anonymous. Use recordings you have permission to download and reuse. The selected windows can contain other sounds, so audition them before distribution. WAV files stay local by default.

### Le Mans team radio

With sound enabled, **Radio ON** shows corner approaches, nearby traffic, pit calls and current flags for the selected onboard car. The blue flag advisory uses same-class lap gaps and closing speed. It does not alter race control or driving physics.

The radio plays timestamped archive excerpts when the corresponding cars and situations are nearby. The recordings favor driver and engineer exchanges from [Ferrari’s 2025 Le Mans film](https://www.youtube.com/watch?v=1TYSo_a8dAw), [Ferrari’s 2026 Le Mans film](https://www.youtube.com/watch?v=EWNlxH3G5LA), the [2025 FIA WEC Full Access episode](https://www.youtube.com/watch?v=rBEVM5znQZA), and the [2026 FIA WEC team-radio reel](https://www.youtube.com/watch?v=t8jPvOWCHZo).

A Full Course Yellow plays a centered race-control transmission once per deployment, interrupting routine chatter. A callout stays on screen when there is no matching recording. The corner and blue-flag displays use the current simulation, while the source link identifies historical audio. Radio transmissions open with a short squelch click. **Radio Test** can filter the complete archive by team, car, year, or call while paused. Run the radio harvester once to install the local WAVs. It uses the same yt-dlp and FFmpeg setup as the engine harvester.

```powershell
python harvest_wec_radio.py --missing-only
```
