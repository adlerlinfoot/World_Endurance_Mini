# World Endurance Mini

An agent-based model of Hypercar and LMGT3 traffic at Le Mans. Watch a line of Hypercars compress behind slower traffic, then stretch as the cars find gaps to pass and accelerate out of corners.

## Run the dashboard

From the repository root, with Python 3.11 or newer and a virtual environment active:

```sh
python -m pip install -r requirements.txt
uvicorn server:app --reload
```

Open http://127.0.0.1:8000. The dashboard uses Canvas and the same-origin `/ws` connection. All tabs share one running simulation.

The rolling start places the Hypercar pack on the approach to the Porsche Curves. Set **LMGT3 traffic** to `0` and press **Reset** for the Hypercar-only baseline. For a comparable run, set it to `20` and reset with the same Hypercar count. Changing LMGT3 count during a run adds or removes traffic immediately. Changing Hypercar count starts a fresh run. Pause and reset preserve the selected grid and speed. Click the unrolled track to inspect a 600 m window and use the arrow keys to pan it. Hover over a car to see its speed, lane and exact position.

The gap chart shows the last 90 simulation seconds. Gap spread is the population standard deviation of the gaps between consecutive Hypercars in race order. P1–P2 is the longitudinal distance between the first two Hypercars. Both values are in metres and use unwrapped race progress. Average lap time covers completed Hypercar laps measured from each car's rolling start position.

## Run headlessly

```python
from sim_core import Simulation

for gt3 in (0, 20):
    race = Simulation(hypercars=12, gt3=gt3, seed=42)
    race.step(6000)  # 300 simulation seconds
    snapshot = race.snapshot()
    print(gt3, snapshot["gap_std"], snapshot["p1_p2_gap"], snapshot["avg_hy_lap"])
```

Physics advances in fixed 0.05 s ticks independently of the 30 Hz WebSocket stream. Cars keep the 7 m same-lane minimum headway through start/finish, including when several cars brake in a queue. Traction loss always scrubs speed and counts an overshoot. The outward lane change requires enough space to preserve that headway.

Run the headless regression suite with `python -m unittest -v`.

The circuit view is an original schematic with segment distances matched to the model. The car sprites simplify livery colours from multiple WEC seasons. [M24 circuit map](https://www.m24-musee.com/en/circuit-map/) · [Iron Lynx Le Mans livery](https://www.ironlynx.com/news/iron-lynx-highlights-day-and-night-for-special-le-mans-24-hours/) · [2025 Le Mans spotter guide](https://storage.googleapis.com/ecm-prod/assets/1/course/4933/2025-24h-le-mans-spotter-guide_a53c19.pdf) · [2025 Imola spotter guide](https://storage.googleapis.com/ecm-prod/assets/1/course/4930/2025-fia-wec-6-hours-of-imola-spotter-guide-v2_3857e5.pdf) · [2026 WEC spotter guide](https://www.fiawec.com/en/race/document/download/2328)
