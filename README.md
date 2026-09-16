# Traffic Congestion Index from Probe (GPS) Data

Most of the projects in this set use fixed-infrastructure sensors — loop
detectors embedded in the road. This one's different: it works from actual
GPS traces of moving vehicles (taxis), which is what "probe data" means in
transportation engineering — congestion inferred from the vehicles
themselves, not from something built into the pavement.

The goal is a Traffic Congestion Index (TCI): a 0-to-1 score for how
congested a part of the city is right now, and a short-term forecast of
where that's headed.

## Why this one's built differently from the others

Raw GPS probe data doesn't come pre-organized into "here's the speed on
this specific road" the way loop-detector datasets do — you get individual
vehicles pinging their location every few seconds, and it's on you to turn
that into something road-network-aware. The rigorous way to do that is
map-matching: snapping every GPS ping onto a specific street segment using
a real road-network graph. That's a substantial project in its own right.

This project takes a coarser, honestly-documented shortcut: instead of
matching to road segments, it bins the city into a spatial grid (~2km
cells) and computes congestion per cell instead of per street. You lose
some precision — a highway and a side street in the same grid cell get
blended together — but you gain something that's actually buildable in a
reasonable scope, and the core idea (aggregate probe speeds against a
free-flow baseline) is the same one commercial probe-data providers use,
just at road-segment resolution instead of grid-cell resolution.

## How TCI is computed

For each grid cell and 15-minute time window:

```
TCI = 1 - (mean_speed_in_that_cell_and_window / that_cell's_free_flow_speed)
```

clipped to [0, 1]. A cell's free-flow speed is its own 95th-percentile
speed across the whole dataset — the best traffic that cell ever sees.
TCI near 0 means free-flowing; near 1 means severely congested.

Speed itself comes straight from consecutive GPS pings within a single
trip: distance between two points (haversine, accounting for the earth's
curvature) divided by the 15-second interval between pings.

## The data — and an important caveat about this repo

[Porto taxi trajectories](https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015) —
GPS traces from all 442 taxis operating in Porto, Portugal, one full year
(mid-2013 to mid-2014), roughly 1.7 million trips. It's a genuinely
well-known, real, open dataset from an ECML/PKDD academic challenge.

**Unlike the other projects in this set, I could not download this data
myself to test against.** It's distributed through Kaggle (needs a free
account to download) and UCI's ML Repository (no login needed, but not a
host I can reach from an automated environment). Both are things a person
can grab in two clicks in a browser; neither is something I could fetch
programmatically. See `data/README.md` for exactly where to get it.

**What that means for the code in this repo:** every function here —
polyline parsing, distance calculation, grid assignment, TCI computation,
windowing, the LSTM itself — is written against the dataset's real,
documented column format and tested against a synthetic file built to
match that format exactly (same columns, same JSON-encoded polyline
structure, same coordinate bounds). The tests pass and the pipeline runs
cleanly end to end. But I have not run it against the real file, so I
can't give you real accuracy numbers the way I could for the other
projects here — that part is on you to run once you've downloaded it, and
whatever numbers you get from the real data are the first real numbers
this project will have seen.

## Layout

```
porto-probe-traffic-congestion-index-lstm/
├── data/
│   ├── raw/          put train.csv here (see data/README.md)
│   ├── processed/     windowed train/val/test data lands here
│   └── README.md
├── src/
│   ├── config.py       grid size, time bins, all the TCI parameters
│   ├── data/
│   │   ├── preprocess.py   the whole pipeline: parse -> grid -> TCI -> windows
│   │   └── dataset.py      PyTorch Dataset wrapper
│   ├── baseline/
│   │   └── simple_baselines.py   persistence forecast
│   ├── models/
│   │   └── lstm.py
│   ├── train.py
│   └── evaluate.py
├── tests/
└── requirements.txt
```

## Running it

```
# after downloading train.csv into data/raw/ — see data/README.md
python -m src.data.preprocess
python -m src.train --ckpt checkpoints/lstm_best.pt
python -m src.evaluate --ckpt checkpoints/lstm_best.pt
```

Preprocessing is the slow step here — it reads the raw CSV in chunks and
walks every GPS ping in every trip, so expect it to take a while on the
full 1.7-million-trip file. `config.py` has a few knobs
(`MIN_TOTAL_OBSERVATIONS_PER_CELL`, `GRID_CELL_SIZE_DEG`) if you want to
trade off coverage against runtime.

## License

MIT.
