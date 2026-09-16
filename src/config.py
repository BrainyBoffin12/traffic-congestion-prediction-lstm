"""
Paths, dataset schema notes, and the grid/time settings used to turn raw
GPS probe trajectories into a Traffic Congestion Index (TCI) time series.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

RAW_FILENAME = "train.csv"

# Where to actually get the data — see data/README.md for full instructions.
# Not auto-downloadable: the official distribution lives on Kaggle (needs a
# free account) or UCI's ML Repository (no login needed, but not reachable
# from an automated fetch here) — this is the one project in this set where
# you get the file yourself rather than running a download script.
DATASET_INFO_URL = (
    "https://archive.ics.uci.edu/dataset/339/"
    "taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015"
)

# ---------------------------------------------------------------------------
# Raw schema (Porto taxi GPS trajectories, ECML/PKDD 2015 challenge):
#   TRIP_ID, CALL_TYPE, ORIGIN_CALL, ORIGIN_STAND, TAXI_ID, TIMESTAMP,
#   DAY_TYPE, MISSING_DATA, POLYLINE
# POLYLINE is a string-encoded list of [longitude, latitude] pairs, one per
# 15-second GPS ping, e.g. "[[-8.61,41.14],[-8.62,41.14],...]"
# TIMESTAMP is the Unix epoch second the trip started.
# ---------------------------------------------------------------------------
GPS_PING_INTERVAL_SECONDS = 15

# Porto's approximate bounding box (used to discard obviously bad GPS pings
# and to define the aggregation grid)
PORTO_MIN_LAT, PORTO_MAX_LAT = 41.0, 41.3
PORTO_MIN_LON, PORTO_MAX_LON = -8.8, -8.4

# ---------------------------------------------------------------------------
# Turning raw pings into a Traffic Congestion Index
#
# This project deliberately does NOT map-match trips onto individual road
# segments — that's a substantial GIS undertaking in its own right (needs a
# real street network graph and a matching algorithm). Instead it uses the
# same idea at a coarser resolution: bin the city into a spatial grid, and
# for each (grid cell, time bin) compute the mean speed of every GPS-to-GPS
# hop that fell inside it. This is a standard, defensible simplification —
# real probe-data aggregation services do something conceptually similar at
# the road-segment level; this does it at the grid-cell level instead.
#
# TCI (Traffic Congestion Index) for a given cell and time bin:
#   TCI = 1 - (mean_speed / free_flow_speed)
# clipped to [0, 1]. free_flow_speed is that cell's own 95th-percentile
# speed across the whole dataset (the "best case" traffic in that cell).
# TCI near 0 = free-flowing; TCI near 1 = severe congestion.
# ---------------------------------------------------------------------------
GRID_CELL_SIZE_DEG = 0.02           # ~2.2km x 1.7km cells at this latitude
TIME_BIN_MINUTES = 15
FREE_FLOW_PERCENTILE = 0.95
MIN_OBSERVATIONS_PER_BIN = 5        # bins with fewer speed samples than this are treated as missing
MIN_TOTAL_OBSERVATIONS_PER_CELL = 500  # cells with too little overall data are dropped entirely
MAX_PLAUSIBLE_SPEED_KMH = 130.0     # discard GPS-noise-induced "speeds" above this

# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------
INPUT_WINDOW_STEPS = 8       # 8 x 15min = 2 hours of history
FORECAST_HORIZON_STEPS = 2   # predict 30 minutes ahead
TRAIN_FRACTION = 0.7
VAL_FRACTION = 0.1

MAX_CELLS = None  # cap for a quick run; None = use every cell that passed the coverage filter

# ---------------------------------------------------------------------------
# Model / training
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 6

RANDOM_SEED = 42
