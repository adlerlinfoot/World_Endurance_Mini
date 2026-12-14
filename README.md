# World Endurance Mini

An agent-based model of Hypercar and LMGT3 traffic at Le Mans. Watch a line of Hypercars compress behind slower traffic, then stretch as the cars find gaps to pass and accelerate out of corners.

## Run the dashboard

From the repository root, with Python 3.11 or newer and a virtual environment active:

```sh
python -m pip install -r requirements.txt
uvicorn server:app --reload
```

Open http://127.0.0.1:8000. The dashboard uses Canvas and the same-origin `/ws` connection. All tabs share one running simulation.

The race opens with a double-file rolling grid on the main straight, with Hypercars leading LMGT3s. Press **Start** to release the grid. Changing LMGT3 count on the grid changes its rear rows. In a full rolling start, the Hypercars need time to catch the back of the LMGT3 field. To see the effect sooner, start with **LMGT3 traffic** at `0`, then raise it to `20` during the run to place traffic ahead. Changing Hypercar count or pressing **Reset** stages a fresh grid at the selected simulation speed. Click the unrolled track to inspect a 600 m window and use the arrow keys to pan it. Hover over a car to see its speed, lane and exact position.

The gap chart shows the last 90 simulation seconds. Gap spread is the population standard deviation of the gaps between consecutive Hypercars in race order. P1–P2 is the longitudinal distance between the first two Hypercars. Both values are in metres and use unwrapped race progress. Average lap time covers completed Hypercar laps measured from each car's rolling start position.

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

Physics advances in fixed 0.05 s ticks independently of the 30 Hz WebSocket stream. Cars keep the 7 m same-lane minimum headway through start/finish, including when several cars brake in a queue. Traction loss always scrubs speed and counts an overshoot. The outward lane change requires enough space to preserve that headway.

Run the headless regression suite with `python -m unittest -v`.

The circuit view is an original schematic with segment distances matched to the model. The car sprites simplify livery colours from multiple WEC seasons. [M24 circuit map](https://www.m24-musee.com/en/circuit-map/) · [Iron Lynx Le Mans livery](https://www.ironlynx.com/news/iron-lynx-highlights-day-and-night-for-special-le-mans-24-hours/) · [2025 Le Mans spotter guide](https://storage.googleapis.com/ecm-prod/assets/1/course/4933/2025-24h-le-mans-spotter-guide_a53c19.pdf) · [2025 Imola spotter guide](https://storage.googleapis.com/ecm-prod/assets/1/course/4930/2025-fia-wec-6-hours-of-imola-spotter-guide-v2_3857e5.pdf) · [2026 WEC spotter guide](https://www.fiawec.com/en/race/document/download/2328)
